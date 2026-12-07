"""No credentials or service calls: validate export boundaries with a fake SDK."""
import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

from cluster import wandb_metrics as exporter


class FakeRun:
    def __init__(self, step):
        self.step = step
        self.resumed = step > 0
        self.summary = {}
        self.rows = []
        self.pending = None
        self.commits = []
        self.definitions = []
        self.finished = []

    def commit_pending(self):
        if self.pending is not None:
            self.rows.append(self.pending)
            self.step = self.pending[0] + 1
            self.pending = None

    def log(self, row, *, step, commit=None):
        # Explicit W&B steps buffer by default until a later step or finish.
        if step > self.step:
            self.commit_pending()
        self.step = step
        self.pending = (step, row)
        self.commits.append(commit)
        if commit:
            self.commit_pending()

    def define_metric(self, *args, **kwargs):
        self.definitions.append((args, kwargs))

    def finish(self, **kwargs):
        self.commit_pending()
        self.finished.append(kwargs)


class FakeSDK:
    Settings = staticmethod(lambda **values: values)

    def __init__(self, step=0):
        self.step = step
        self.calls = []
        self.runs = []

    def init(self, **kwargs):
        self.calls.append(kwargs)
        run = FakeRun(self.step)
        self.runs.append(run)
        return run


class MetricsExporterTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.source = self.root / "sensitive-personal-name"
        self.source.mkdir()
        self.state = self.root / "tracking"
        (self.source / "resolved-config.json").write_text(json.dumps({
            "preservation_weight": 0.01, "max_grad_norm": 1.0, "updates": 3,
            "output": "/private/personal/path", "api_key": "not-a-real-key"}))
        self.write_rows()

    def write_rows(self, times=(10, 20, 30)):
        (self.source / "train.jsonl").write_text("".join(json.dumps({
            "step": i, "loss": i * .1, "transport": .01,
            "preservation": 1, "grad_norm": 2, "step_seconds": seconds,
            "prompt": "private prompt must not leave this machine", "prompt_ids": [900],
        }) + "\n" for i, seconds in enumerate(times, 1)))

    def export(self, sdk, **kwargs):
        return exporter.export_runs([self.source], "test-team", "Project With Spaces",
                                    self.state, sdk=sdk, **kwargs)

    def test_project_url_preserves_spaces_and_uses_separate_api_host(self):
        for url in ("https://forge.coreweave.com/wandb/test-team/Project%20With%20Spaces",
                    "https://wandb.ai/test-team/Project%20With%20Spaces"):
            self.assertEqual(exporter.destination(url), ("test-team", "Project With Spaces"))
        self.assertEqual(exporter.PRIVACY_SETTINGS["base_url"], "https://api.forge.coreweave.com")
        for url in ("https://evil.test/test-team/project", "http://wandb.ai/team/project",
                    "https://user:secret@wandb.ai/team/project", "https://wandb.ai/team/project/runs/id",
                    "https://wandb.ai/team/project?key=secret", "https://wandb.ai/team/%2Froot"):
            with self.subTest(url=url), self.assertRaises(ValueError):
                exporter.destination(url)

    def test_snapshot_payload_privacy_and_explicit_sdk_settings(self):
        sdk = FakeSDK()
        result = self.export(sdk)
        self.assertEqual(result["exports"][0]["new_history_rows"], 3)
        call = sdk.calls[0]
        self.assertEqual(call["config"]["preservation_weight"], .01)
        self.assertNotIn("output", call["config"])
        self.assertEqual(call["settings"]["host"], "metrics-exporter")
        self.assertEqual(call["settings"]["console"], "off")
        for key in ("disable_code", "disable_git", "x_disable_meta", "x_disable_machine_info", "x_disable_stats", "label_disable"):
            self.assertTrue(call["settings"][key])
        self.assertFalse(call["settings"]["x_save_requirements"])
        sent = json.dumps([call["config"], call["name"], sdk.runs[0].rows, sdk.runs[0].summary])
        for secret in ("private", "sensitive-personal-name", "prompt_ids", "900", "not-a-real-key"):
            self.assertNotIn(secret, sent)
        self.assertEqual(sdk.runs[0].finished, [{"exit_code": 0}])
        self.assertFalse(sdk.runs[0].summary["export/source_training_complete"])

    def test_server_resume_step_prevents_duplicate_rows(self):
        self.export(FakeSDK())
        resumed = FakeSDK(step=4)
        self.export(resumed)
        self.assertEqual(resumed.runs[0].rows, [])
        self.assertEqual(resumed.calls[0]["resume"], "allow")
        self.write_rows((10, 20, 30, 40))
        appended = FakeSDK(step=4)
        result = self.export(appended)
        self.assertEqual(result["exports"][0]["new_history_rows"], 1)
        self.assertEqual(appended.runs[0].rows[0][0], 4)

    def test_local_state_does_not_skip_unacknowledged_server_rows(self):
        self.export(FakeSDK())
        partially_received = FakeSDK(step=3)
        self.export(partially_received)
        self.assertEqual([step for step, _ in partially_received.runs[0].rows], [3])

    def test_changed_history_or_config_requires_new_revision(self):
        self.export(FakeSDK())
        self.write_rows((10, 99, 30))
        with self.assertRaisesRegex(ValueError, "history changed"):
            self.export(FakeSDK())
        self.export(FakeSDK(), revision="corrected")
        self.write_rows()
        path = self.source / "resolved-config.json"
        value = json.loads(path.read_text())
        value["preservation_weight"] = .005
        path.write_text(json.dumps(value))
        with self.assertRaisesRegex(ValueError, "configuration differs"):
            self.export(FakeSDK())

    def test_follow_missing_run_never_creates_training_directory(self):
        missing = self.root / "not-yet-prepared"
        sdk = FakeSDK()
        with mock.patch.object(exporter.time, "monotonic", side_effect=[0, 2]):
            result = exporter.export_runs([missing], "team", "project", self.state,
                                          follow=True, max_seconds=1, sdk=sdk)
        self.assertFalse(missing.exists())
        self.assertEqual(sdk.calls, [])
        self.assertFalse(result["exports"][0]["started"])

    def test_follow_waits_and_picks_up_new_updates(self):
        sdk = FakeSDK()
        def advance(_):
            self.write_rows((10, 20, 30, 40))
            (self.source / "status.json").write_text('{"status":"benchmark_complete"}')
        with mock.patch.object(exporter.time, "sleep", side_effect=advance):
            result = self.export(sdk, follow=True)
        self.assertEqual(result["exports"][0]["new_history_rows"], 4)
        self.assertTrue(sdk.runs[0].summary["export/source_benchmark_complete"])
        self.assertEqual(len(sdk.calls), 1)

    def test_follow_commits_latest_point_before_waiting_without_replaying_rows(self):
        sdk = FakeSDK()
        polls = 0

        def advance(_):
            nonlocal polls
            polls += 1
            run = sdk.runs[0]
            # The last point must be visible while the uploader stays open,
            # including a poll with no new source rows.
            self.assertEqual([step for step, _ in run.rows], [1, 2, 3])
            self.assertEqual(run.rows[-1][1]["optimizer_step"], 3)
            self.assertEqual(run.commits, [True, True, True])
            self.assertEqual(run.step, 4)
            self.assertIsNone(run.pending)
            self.assertEqual(run.finished, [])
            if polls == 2:
                self.write_rows((10, 20, 30, 40))
                (self.source / "status.json").write_text('{"status":"complete"}')

        with mock.patch.object(exporter.time, "sleep", side_effect=advance):
            result = self.export(sdk, follow=True)
        self.assertEqual(polls, 2)
        self.assertEqual(result["exports"][0]["new_history_rows"], 4)
        self.assertEqual([step for step, _ in sdk.runs[0].rows], [1, 2, 3, 4])
        self.assertEqual(sdk.runs[0].commits, [True] * 4)
        self.assertEqual(sdk.runs[0].step, 5)

    def test_multiple_sources_get_separate_ids_and_sessions(self):
        other = self.root / "other"
        other.mkdir()
        (other / "resolved-config.json").write_text('{"preservation_weight":0.005}')
        sdk = FakeSDK()
        result = exporter.export_runs([self.source, other], "team", "project", self.state, sdk=sdk)
        self.assertEqual(len({item["id"] for item in result["exports"]}), 2)
        self.assertEqual(len(sdk.calls), 2)
        self.assertTrue(all(run.finished == [{"exit_code": 0}] for run in sdk.runs))

    def test_dry_run_never_imports_sdk_or_creates_state(self):
        with mock.patch.object(exporter, "load_sdk", side_effect=AssertionError("No SDK")), contextlib.redirect_stdout(io.StringIO()) as output:
            exporter.main(["--project-url", "https://wandb.ai/team/project", "--runs", str(self.source),
                           "--state-root", str(self.state)])
        self.assertFalse(json.loads(output.getvalue())["network_writes"])
        self.assertFalse(self.state.exists())

    def test_unknown_remote_run_fails_without_manufacturing_source_receipt(self):
        sdk = FakeSDK(step=3)
        with self.assertRaisesRegex(ValueError, "without a local source receipt"):
            self.export(sdk)
        self.assertEqual(sdk.calls[0]["resume"], "never")
        self.assertEqual(sdk.runs[0].rows, [])
        self.assertEqual(list(self.state.glob("*/export-state.json")), [])

    def test_intent_is_saved_before_submitting_history(self):
        sdk = FakeSDK()
        with mock.patch.object(exporter, "atomic_json", side_effect=OSError("fixture disk full")):
            with self.assertRaises(OSError):
                self.export(sdk)
        self.assertEqual(sdk.runs[0].rows, [])
        self.assertEqual(sdk.runs[0].finished, [{"exit_code": 1}])

    def test_state_inside_source_or_alias_is_rejected(self):
        alias = self.root / "alias"
        alias.symlink_to(self.source, target_is_directory=True)
        for state in (self.source / "tracking", self.root, alias / "tracking"):
            with self.subTest(state=state), self.assertRaisesRegex(ValueError, "must not overlap"):
                exporter.export_runs([self.source], "team", "project", state, sdk=FakeSDK())

    def test_all_runs_finish_even_if_one_finish_fails(self):
        other = self.root / "other"
        other.mkdir()
        (other / "resolved-config.json").write_text('{"preservation_weight":0.005}')
        sdk = FakeSDK()
        original_init = sdk.init
        def init(**kwargs):
            run = original_init(**kwargs)
            if len(sdk.runs) == 1:
                run.finish = mock.Mock(side_effect=RuntimeError("fixture unavailable"))
            return run
        sdk.init = init
        with self.assertRaisesRegex(ValueError, "could not confirm"):
            exporter.export_runs([self.source, other], "team", "project", self.state, sdk=sdk)
        self.assertEqual(sdk.runs[1].finished, [{"exit_code": 0}])

    def test_managed_sdk_symlink_cannot_write_into_source(self):
        run_id = exporter.export_id(self.source, "team", "project")
        directory = self.state / run_id
        directory.mkdir(parents=True)
        (directory / "sdk").symlink_to(self.source, target_is_directory=True)
        with self.assertRaisesRegex(ValueError, "symlinked write targets"):
            exporter.export_runs([self.source], "team", "project", self.state, sdk=FakeSDK())

    def test_concurrent_export_lock_is_rejected(self):
        path = self.state / "export.lock"
        with exporter.export_lock(path), self.assertRaisesRegex(ValueError, "Another uploader"):
            with exporter.export_lock(path):
                self.fail("Should not acquire the same exclusive lock twice")


if __name__ == "__main__":
    unittest.main()
