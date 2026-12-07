import json
from pathlib import Path
import subprocess
import tempfile
import unittest

from cluster.stop_geometry_at import latest_progress, observe_once


class StopGeometryTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name).resolve()
        (self.root / "logs").mkdir()
        self.log = self.root / "logs/public5k64-geometry-123.out"
        self.record = (f"JobId=123 JobName=public5k64-geometry UserId=testuser(1) "
            f"JobState=RUNNING WorkDir={self.root} Command={self.root}/cluster/public5k64_gpu.sbatch "
            f"StdOut={self.log} StdErr= ")
        self.calls = []

    def runner(self, argv, **kwargs):
        self.calls.append(argv)
        return subprocess.CompletedProcess(argv, 0, self.record if argv[0] == "scontrol" else "", "")

    def progress(self, count, total=5500):
        self.log.write_text('ORIGINAL_ANCHORS ' + json.dumps(dict(completed_prompts=count, total_prompts=total)) + '\n')

    def test_waiting_does_not_cancel(self):
        self.progress(1999)
        result = observe_once(123, 2000, self.root, user="testuser", runner=self.runner)
        self.assertEqual(result["status"], "waiting")
        self.assertEqual(len(self.calls), 1)

    def test_threshold_rechecks_and_cancels_only_target(self):
        for count in (2000, 2002):
            self.progress(count)
            self.calls.clear()
            result = observe_once(123, 2000, self.root, user="testuser", runner=self.runner)
            self.assertEqual(result["status"], "cancellation_requested")
            self.assertEqual(self.calls, [["scontrol", "show", "job", "-o", "123"],
                ["scontrol", "show", "job", "-o", "123"], ["scancel", "123"]])

    def test_smaller_threshold_waits_for_1000_saved_prompts(self):
        self.progress(999)
        waiting = observe_once(123, 1000, self.root, user="testuser", runner=self.runner)
        self.assertEqual(waiting["status"], "waiting")
        self.assertFalse(any(call[0] == "scancel" for call in self.calls))
        self.progress(1000)
        self.calls.clear()
        stopped = observe_once(123, 1000, self.root, user="testuser", runner=self.runner)
        self.assertEqual(stopped["status"], "cancellation_requested")
        self.assertEqual(self.calls, [["scontrol", "show", "job", "-o", "123"],
            ["scontrol", "show", "job", "-o", "123"], ["scancel", "123"]])

    def test_wrong_job_identity_never_cancels(self):
        self.progress(2000)
        original = self.record
        for before, after in [("JobId=123", "JobId=124"), ("JobName=public5k64-geometry", "JobName=training"),
                              ("UserId=testuser", "UserId=another"), ("public5k64_gpu.sbatch", "variant.sbatch"),
                              (str(self.log), str(self.root / "other.out"))]:
            self.record = original.replace(before, after)
            self.calls.clear()
            with self.assertRaises(ValueError):
                observe_once(123, 2000, self.root, user="testuser", runner=self.runner)
            self.assertFalse(any(c[0] == "scancel" for c in self.calls))

    def test_partial_lines_and_wrong_population(self):
        self.progress(1999)
        with self.log.open('a') as stream:
            stream.write('ORIGINAL_ANCHORS {"completed_prompts":2000,"total_prompts":5500}')
        self.assertEqual(latest_progress(self.log)["completed_prompts"], 1999)
        self.progress(2000, total=2500)
        with self.assertRaises(ValueError):
            latest_progress(self.log)

    def test_finished_job_is_not_cancelled(self):
        self.progress(2000)
        self.record = self.record.replace("JobState=RUNNING", "JobState=COMPLETED")
        result = observe_once(123, 2000, self.root, user="testuser", runner=self.runner)
        self.assertEqual(result["status"], "target_finished")
        self.assertEqual(len(self.calls), 1)

    def test_controller_failure_is_not_success(self):
        def failure(argv, **kwargs):
            return subprocess.CompletedProcess(argv, 1, "", "Connection refused")
        with self.assertRaises(RuntimeError):
            observe_once(123, 2000, self.root, user="testuser", runner=failure)

    def test_second_query_must_still_identify_same_active_job(self):
        self.progress(2000)
        original = self.record
        for replacement, fails in [("JobName=training", True), ("JobState=COMPLETED", False)]:
            self.calls.clear()
            def changed(argv, **kwargs):
                self.calls.append(argv)
                record = original
                if len(self.calls) == 2:
                    record = original.replace("JobName=public5k64-geometry", replacement) if fails else original.replace("JobState=RUNNING", replacement)
                return subprocess.CompletedProcess(argv, 0, record, "")
            if fails:
                with self.assertRaises(ValueError):
                    observe_once(123, 2000, self.root, user="testuser", runner=changed)
            else:
                self.assertEqual(observe_once(123, 2000, self.root, user="testuser", runner=changed)["status"], "target_finished")
            self.assertFalse(any(c[0] == "scancel" for c in self.calls))


if __name__ == '__main__':
    unittest.main()
