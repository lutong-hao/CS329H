"""Pairing, score-cache and prompt-bootstrap tests require only the standard library."""
import copy
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from scripts import evaluate_sft_pickscore as evaluator


class PickScoreEvaluationTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)

    def make_run(self, name, adapted=False):
        path = self.root / name
        path.mkdir()
        image = path / "image.png"
        image.write_bytes(b"image data " + name.encode())
        base = dict(id="student/model", resolved_revision="a" * 40)
        run = dict(status="complete", split="validation", expected_samples=1, completed_samples=1,
            selected_prompts=1, model=dict(base, role="student"),
            lora=dict(sha256="b" * 64, base_model=base) if adapted else None,
            generation=dict(samples_per_prompt=1, seed=329, guidance_scale=7.5, height=512,
                            width=512, num_inference_steps=30),
            source_manifest=dict(sha256="c" * 64), scheduler_config=dict(beta_start=.01, _use_default_values=["b", "a"]))
        row = dict(file_name="image.png", text="A bird", prompt_id="p1", sample_index=0, seed=10,
            split="validation", model_role="student", model_id=base["id"], model_revision=base["resolved_revision"],
            lora_sha256="b" * 64 if adapted else None, image_sha256=evaluator.file_sha256(image), nsfw_content_detected=False)
        (path / "run.json").write_text(json.dumps(run))
        (path / "metadata.jsonl").write_text(json.dumps(row) + "\n")
        return path, run, row

    def test_matched_pair_and_scheduler_set_order(self):
        original, _, _ = self.make_run("original")
        adapted, run, _ = self.make_run("sft", True)
        run["scheduler_config"]["_use_default_values"].reverse()
        (adapted / "run.json").write_text(json.dumps(run))
        pairs, _ = evaluator.pair_runs(original, adapted)
        self.assertEqual(len(pairs), 1)
        self.assertEqual(pairs[0]["seed"], 10)
        (adapted / "image.png").write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "checksum"):
            evaluator.pair_runs(original, adapted)

    def test_seed_text_and_generation_mismatch_rejected(self):
        original, _, _ = self.make_run("original")
        adapted, run, row = self.make_run("sft", True)
        for field, value in (("seed", 11), ("text", "Different bird")):
            changed = dict(row, **{field: value})
            (adapted / "metadata.jsonl").write_text(json.dumps(changed) + "\n")
            with self.subTest(field=field), self.assertRaises(ValueError):
                evaluator.pair_runs(original, adapted)
        (adapted / "metadata.jsonl").write_text(json.dumps(row) + "\n")
        run["generation"]["num_inference_steps"] = 10
        (adapted / "run.json").write_text(json.dumps(run))
        with self.assertRaisesRegex(ValueError, "generation settings"):
            evaluator.pair_runs(original, adapted)

    def test_cache_rejects_changed_provenance_duplicate_and_nonfinite(self):
        original, _, _ = self.make_run("original")
        adapted, _, _ = self.make_run("sft", True)
        pairs, _ = evaluator.pair_runs(original, adapted)
        row = dict(pairs[0], provenance_fingerprint="fingerprint", original_score=2., sft_score=3., gain=1., win=1.)
        path = self.root / "scores.jsonl"
        path.write_text(json.dumps(row) + "\n")
        self.assertEqual(len(evaluator.validate_cache(path, pairs, "fingerprint")), 1)
        with self.assertRaisesRegex(ValueError, "provenance"):
            evaluator.validate_cache(path, pairs, "changed")
        path.write_text((json.dumps(row) + "\n") * 2)
        with self.assertRaisesRegex(ValueError, "duplicate"):
            evaluator.validate_cache(path, pairs, "fingerprint")
        row["sft_score"] = float("nan")
        path.write_text(json.dumps(row) + "\n")
        with self.assertRaisesRegex(ValueError, "non-finite"):
            evaluator.validate_cache(path, pairs, "fingerprint")

    def test_prompt_bootstrap_keeps_seed_pairs_clustered_and_half_ties(self):
        # Unequal sizes make incorrect image-weighted aggregation observable.
        rows = [dict(prompt_id="p1", text="One", original_score=0., sft_score=2., gain=2., win=1.)]
        rows += [dict(prompt_id="p2", text="Two", original_score=0., sft_score=0., gain=0., win=.5)] * 3
        prompts, report = evaluator.summarize(rows, bootstrap=2000, seed=329)
        self.assertEqual(report["metrics"]["gain"]["mean"], 1.)
        self.assertEqual(report["metrics"]["gain"]["ci95"], [0., 2.])
        self.assertEqual(report["metrics"]["sample_win_fraction"]["mean"], .75)
        self.assertEqual(report["metrics"]["sample_win_fraction"]["ci95"], [.5, 1.])
        self.assertEqual(report["image_pair_ties"], 3)
        self.assertEqual((prompts, report), evaluator.summarize(rows, bootstrap=2000, seed=329))

    def test_safety_sensitivity_does_not_remove_primary_rows(self):
        rows = [dict(prompt_id="p1", text="One", original_score=0., sft_score=1., gain=1., win=1.,
                     original_safety_flag=False, sft_safety_flag=False),
                dict(prompt_id="p1", text="One", original_score=0., sft_score=-1., gain=-1., win=0.,
                     original_safety_flag=False, sft_safety_flag=True)]
        before = copy.deepcopy(rows)
        result = evaluator.safety_diagnostics(rows, 100, 329)
        self.assertEqual(rows, before)
        self.assertEqual(result["counts"]["sft_only_flagged"], 1)
        self.assertEqual(result["counts"]["jointly_unflagged_pairs"], 1)
        self.assertEqual(result["jointly_unflagged_sensitivity"]["metrics"]["gain"]["mean"], 1.)
        self.assertEqual(evaluator.summarize(rows, 100, 329)[1]["metrics"]["gain"]["mean"], 0.)

    def test_output_refuses_unrelated_files_and_import_is_lazy(self):
        (self.root / "notes.txt").write_text("keep this")
        with self.assertRaisesRegex(ValueError, "unrelated"):
            with evaluator.output_lock(self.root):
                self.fail("Unrelated output must not be opened")
        result = subprocess.run([sys.executable, "-c", "import sys; from scripts import evaluate_sft_pickscore; assert 'torch' not in sys.modules"],
                                cwd=Path(__file__).resolve().parents[1], capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)


if __name__ == "__main__":
    unittest.main()
