"""Verify comparison integrity and matched student sampling conditions."""
import copy
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "compare.py"
MODULE_SPEC = importlib.util.spec_from_file_location("compare", SCRIPT)
compare = importlib.util.module_from_spec(MODULE_SPEC)
MODULE_SPEC.loader.exec_module(compare)


class ComparisonTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)

    def make_run(self, name="original", role="student", lora=None):
        path = self.root / name
        path.mkdir()
        image = path / "image.png"
        image.write_bytes(b"test image contents")
        run = {"status": "complete", "split": "validation", "expected_samples": 1,
               "completed_samples": 1, "selected_prompts": 1,
               "model": {"role": role, "id": role + "/model", "resolved_revision": "a" * 40},
               "lora": {"sha256": lora} if lora else None,
               "generation": {"samples_per_prompt": 1, "seed": 329, "guidance_scale": 7.5}}
        row = {"file_name": image.name, "text": "A cup <on> a table", "prompt_id": "p1",
               "sample_index": 0, "seed": 1, "split": "validation", "model_role": role,
               "model_id": role + "/model", "model_revision": "a" * 40,
               "lora_sha256": lora, "image_sha256": compare.file_sha256(image),
               "nsfw_content_detected": None}
        (path / "run.json").write_text(json.dumps(run))
        (path / "metadata.jsonl").write_text(json.dumps(row) + "\n")
        return path, run, row

    def test_complete_matching_students_allow_lora_difference(self):
        original, _, _ = self.make_run()
        adapted, _, _ = self.make_run("adapted", lora="b" * 64)
        runs = [("Original", *compare.load_run(original)), ("SFT", *compare.load_run(adapted))]
        self.assertEqual(compare.validate_comparison(runs), {("p1", 0)})

    def test_teacher_can_have_different_generation_settings(self):
        student, _, _ = self.make_run()
        teacher, run, _ = self.make_run("teacher", role="teacher")
        run["generation"]["guidance_scale"] = 5.0
        (teacher / "run.json").write_text(json.dumps(run))
        runs = [("Original", *compare.load_run(student)), ("Teacher", *compare.load_run(teacher))]
        self.assertEqual(compare.validate_comparison(runs), {("p1", 0)})

    def test_changed_image_hash_is_rejected(self):
        path, _, _ = self.make_run()
        (path / "image.png").write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "checksum"):
            compare.load_run(path)

    def test_incomplete_counts_and_duplicate_samples_are_rejected(self):
        path, run, row = self.make_run()
        for changes in ({"status": "running"}, {"completed_samples": 0}, {"expected_samples": 2, "completed_samples": 2}):
            (path / "run.json").write_text(json.dumps({**run, **changes}))
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                compare.load_run(path)
        (path / "run.json").write_text(json.dumps(run))
        (path / "metadata.jsonl").write_text((json.dumps(row) + "\n") * 2)
        with self.assertRaisesRegex(ValueError, "Duplicate sample"):
            compare.load_run(path)

    def test_model_metadata_and_lora_identity_must_match_run(self):
        path, _, row = self.make_run()
        for key in ("model_role", "model_id", "model_revision", "lora_sha256", "split"):
            (path / "metadata.jsonl").write_text(json.dumps({**row, key: "changed"}) + "\n")
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, "differs from run.json"):
                compare.load_run(path)

    def test_path_traversal_is_rejected(self):
        path, _, row = self.make_run()
        (path / "metadata.jsonl").write_text(json.dumps({**row, "file_name": "../other.png"}) + "\n")
        with self.assertRaisesRegex(ValueError, "filename"):
            compare.load_run(path)

    def test_student_model_and_settings_must_match(self):
        original, _, _ = self.make_run()
        adapted, _, _ = self.make_run("adapted", lora="b" * 64)
        baseline = [("Original", *compare.load_run(original)), ("SFT", *compare.load_run(adapted))]
        for field, value in (("id", "different/model"), ("resolved_revision", "c" * 40)):
            runs = copy.deepcopy(baseline)
            runs[1][1]["model"][field] = value
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, "Student model"):
                compare.validate_comparison(runs)
        runs = copy.deepcopy(baseline)
        runs[1][1]["generation"]["guidance_scale"] = 1.0
        with self.assertRaisesRegex(ValueError, "generation settings"):
            compare.validate_comparison(runs)

    def test_student_sample_seeds_must_match(self):
        original, _, _ = self.make_run()
        adapted, _, _ = self.make_run("adapted", lora="b" * 64)
        runs = [("Original", *compare.load_run(original)), ("SFT", *compare.load_run(adapted))]
        runs[1][2][("p1", 0)][0]["seed"] = 2
        with self.assertRaisesRegex(ValueError, "Student seeds"):
            compare.validate_comparison(runs)

    def test_html_cli_uses_verified_runs_and_escapes_prompt_text(self):
        original, _, _ = self.make_run()
        teacher, _, _ = self.make_run("teacher", role="teacher")
        output = self.root / "review.html"
        result = subprocess.run([sys.executable, "-S", str(SCRIPT), "--run", f"Original={original}",
                                 "--run", f"Teacher={teacher}", "--output", str(output)],
                                capture_output=True, text=True, check=False)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("A cup &lt;on&gt; a table", output.read_text())
        self.assertIn('src="original/image.png"', output.read_text())


if __name__ == "__main__":
    unittest.main()
