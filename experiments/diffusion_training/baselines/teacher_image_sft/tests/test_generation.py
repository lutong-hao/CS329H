"""CPU-only tests for experiment identity, cache integrity, and recovery."""

import copy
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock


SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "generate.py"
SPEC = importlib.util.spec_from_file_location("generate", SCRIPT)
generation = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(generation)


class GenerationTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.config = self.root / "config.json"
        self.prompts = self.root / "validation.jsonl"
        self.output = self.root / "images"
        model = {"id": "example/model", "revision": "main", "height": 512,
                 "width": 512, "guidance_scale": 7.5, "num_inference_steps": 30}
        self.config.write_text(json.dumps({"seed": 329, "models": {"teacher": model, "student": model},
                                          "generation": {"samples_per_prompt": 2, "scheduler": "ddim",
                                                         "precision": "fp16", "batch_size": 1}}))
        self.prompt_rows = [{"prompt_id": "p1", "prompt": "A blue cup", "split": "validation"},
                            {"prompt_id": "p2", "prompt": "A red cup", "split": "validation"}]
        self.write_prompts(self.prompt_rows)
        self.argv = ["--config", str(self.config), "--model", "student", "--split", "validation",
                     "--prompts", str(self.prompts), "--output-dir", str(self.output)]
        self.args = generation.parse_args(self.argv)
        self.spec, self.selected = generation.build_spec(self.args)
        self.requests = generation.sample_requests(self.spec, self.selected)
        self.revision = "a" * 40

    def write_prompts(self, rows):
        self.prompts.write_text("".join(json.dumps(row) + "\n" for row in rows))

    def make_run(self, completed=0, status="running"):
        self.output.mkdir(exist_ok=True)
        run = copy.deepcopy(self.spec)
        run["model"]["resolved_revision"] = self.revision
        run.update(status=status, completed_samples=completed)
        generation.atomic_json(self.output / "run.json", run)
        return run

    def make_row(self, index=0):
        self.output.mkdir(exist_ok=True)
        request = self.requests[index]
        image_path = self.output / request["file_name"]
        # Integrity helpers do not decode images or import Pillow.
        image_path.write_bytes(generation.PNG_SIGNATURE + b"test image bytes")
        return {**request, "model_revision": self.revision,
                "image_sha256": generation.sha256_file(image_path), "nsfw_content_detected": None}

    def test_model_independent_seed_and_safe_file_name(self):
        teacher = copy.deepcopy(self.spec)
        teacher["model"]["role"] = "teacher"
        teacher_requests = generation.sample_requests(teacher, self.selected)
        self.assertEqual([row["seed"] for row in self.requests], [row["seed"] for row in teacher_requests])
        self.assertEqual(generation.sample_seed(329, "p1", 0), generation.sample_seed(329, "p1", 0))
        self.assertNotEqual(generation.sample_seed(329, "p1", 0), generation.sample_seed(329, "p1", 1))
        self.assertNotEqual(generation.sample_seed(329, "p1", 0), generation.sample_seed(330, "p1", 0))
        self.assertNotIn("/", generation.sample_filename("../../danger", 0))
        self.assertEqual(len({row["file_name"] for row in self.requests}), 4)

    def test_prompt_validation_checks_rows_beyond_limit(self):
        self.write_prompts(self.prompt_rows + [self.prompt_rows[0]])
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            generation.load_prompts(self.prompts, "validation", limit=1)
        self.write_prompts([{**self.prompt_rows[0], "split": "train"}])
        with self.assertRaisesRegex(ValueError, "expected split"):
            generation.load_prompts(self.prompts, "validation")

    def test_invalid_sampling_settings_rejected(self):
        for key, value in (("samples_per_prompt", 0), ("batch_size", True), ("scheduler", "euler")):
            config = json.loads(self.config.read_text())
            config["generation"][key] = value
            bad_path = self.root / "bad.json"
            bad_path.write_text(json.dumps(config))
            with self.subTest(key=key), self.assertRaises(ValueError):
                generation.read_config(bad_path, "student")

    def test_cpu_precision_is_explicit(self):
        args = generation.parse_args(self.argv + ["--device", "cpu"])
        spec, _ = generation.build_spec(args)
        self.assertEqual(spec["generation"]["precision"], "fp32")

    def test_resume_rejects_changed_experiment(self):
        run = self.make_run()
        generation.validate_resume(self.spec, run)
        for field in ("split", "expected_samples", "source_manifest", "generation", "lora"):
            changed = copy.deepcopy(self.spec)
            changed[field] = "changed"
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, "Cannot resume"):
                generation.validate_resume(changed, run)
        run["model"]["resolved_revision"] = "main"
        with self.assertRaisesRegex(ValueError, "immutable"):
            generation.validate_resume(self.spec, run)

    def test_resume_validates_hashes_and_duplicate_rows(self):
        self.make_run()
        row = self.make_row()
        generation.append_metadata(self.output / "metadata.jsonl", row)
        _, completed = generation.inspect_run(self.spec, self.requests, self.output)
        self.assertEqual(completed, {row["file_name"]})
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            generation.validate_metadata([row, row], self.requests, self.output, self.revision)
        (self.output / row["file_name"]).write_bytes(generation.PNG_SIGNATURE + b"changed")
        with self.assertRaisesRegex(ValueError, "corrupt or changed"):
            generation.inspect_run(self.spec, self.requests, self.output)

    def test_resume_rejects_missing_and_inconsistent_outputs(self):
        self.make_run()
        row = self.make_row()
        incorrect = {**row, "text": "Changed prompt"}
        with self.assertRaisesRegex(ValueError, "Metadata mismatch"):
            generation.validate_metadata([incorrect], self.requests, self.output, self.revision)
        (self.output / row["file_name"]).unlink()
        with self.assertRaisesRegex(ValueError, "missing"):
            generation.validate_metadata([row], self.requests, self.output, self.revision)

    def test_orphan_without_metadata_is_regenerated(self):
        self.make_run()
        self.make_row()  # PNG saved before the metadata append was interrupted.
        _, completed = generation.inspect_run(self.spec, self.requests, self.output)
        self.assertEqual(completed, set())

    def test_incomplete_cache_cannot_claim_completion(self):
        self.make_run(status="complete", completed=4)
        row = self.make_row()
        generation.append_metadata(self.output / "metadata.jsonl", row)
        with self.assertRaisesRegex(ValueError, "claims completion"):
            generation.inspect_run(self.spec, self.requests, self.output)

    def test_torn_final_metadata_can_recover_but_middle_corruption_fails(self):
        self.make_run()
        row = self.make_row()
        path = self.output / "metadata.jsonl"
        generation.append_metadata(path, row)
        complete_bytes = path.read_bytes()
        with path.open("ab") as stream:
            stream.write(b'{"file_name":')
        with self.assertRaisesRegex(ValueError, "Corrupt metadata"):
            generation.load_metadata(path)
        self.assertEqual(generation.load_metadata(path, repair_tail=True), [row])
        self.assertEqual(path.read_bytes(), complete_bytes)
        path.write_bytes(b"broken\n" + complete_bytes)
        with self.assertRaisesRegex(ValueError, "Corrupt metadata"):
            generation.load_metadata(path, repair_tail=True)

    def test_append_handles_valid_row_without_final_newline(self):
        self.make_run()
        rows = [self.make_row(0), self.make_row(1)]
        path = self.output / "metadata.jsonl"
        path.write_text(json.dumps(rows[0]))
        generation.append_metadata(path, rows[1])
        self.assertEqual(generation.load_metadata(path), rows)

    def test_safety_flags_are_retained_and_required(self):
        row = self.make_row()
        for flag in (None, False, True):
            row["nsfw_content_detected"] = flag
            self.assertEqual(generation.validate_metadata([row], self.requests, self.output, self.revision), {row["file_name"]})
        del row["nsfw_content_detected"]
        with self.assertRaisesRegex(ValueError, "safety result"):
            generation.validate_metadata([row], self.requests, self.output, self.revision)

    def test_lora_requires_complete_provenance_and_matching_hash(self):
        adapter = self.root / "adapter"
        adapter.mkdir()
        weights = adapter / "pytorch_lora_weights.safetensors"
        weights.write_bytes(b"weights")
        with self.assertRaisesRegex(ValueError, "provenance"):
            generation.describe_lora(adapter)
        provenance = {"status": "complete", "lora_sha256": generation.sha256_file(weights),
                      "spec": {"student": {"id": "example/model", "resolved_revision": self.revision}}}
        (adapter / "sft_run.json").write_text(json.dumps(provenance))
        descriptor = generation.describe_lora(adapter)
        self.assertEqual(descriptor["base_model"]["resolved_revision"], self.revision)
        weights.write_bytes(b"changed weights")
        with self.assertRaisesRegex(ValueError, "checksum"):
            generation.describe_lora(adapter)

    def test_dry_run_needs_no_site_packages_or_output_writes(self):
        result = subprocess.run([sys.executable, "-S", str(SCRIPT), *self.argv, "--dry-run"],
                                text=True, capture_output=True, check=False)
        self.assertEqual(result.returncode, 0, result.stderr)
        output = json.loads(result.stdout)
        self.assertEqual(output["remaining_samples"], 4)
        self.assertFalse(output["downloads"])
        self.assertFalse(self.output.exists())

    def test_complete_generation_rerun_preserves_training_fingerprint(self):
        self.make_run(completed=len(self.requests), status="complete")
        for index in range(len(self.requests)):
            generation.append_metadata(self.output / "metadata.jsonl", self.make_row(index))
        manifest = self.output / "run.json"
        metadata = self.output / "metadata.jsonl"
        before_manifest = manifest.read_bytes()
        before_metadata = metadata.read_bytes()
        before_mtime = manifest.stat().st_mtime_ns
        # Exercise the actual complete-run branch without requiring GPU packages.
        # Any model initialization would fail with these sentinel classes.
        fake_torch = SimpleNamespace(
            cuda=SimpleNamespace(is_available=lambda: True, get_device_name=lambda index: "test GPU"),
            version=SimpleNamespace(cuda="test CUDA"),
            backends=SimpleNamespace(cuda=SimpleNamespace(matmul=SimpleNamespace()), cudnn=SimpleNamespace()),
        )
        fake_diffusers = SimpleNamespace(__version__="0.35.1", DDIMScheduler=None,
                                        StableDiffusionPipeline=None, StableDiffusionXLPipeline=None)
        with mock.patch.dict(sys.modules, {"torch": fake_torch, "diffusers": fake_diffusers,
                                         "huggingface_hub": SimpleNamespace(HfApi=None)}):
            generation.generate(self.spec, self.requests, self.output)
        self.assertEqual(manifest.read_bytes(), before_manifest)
        self.assertEqual(metadata.read_bytes(), before_metadata)
        self.assertEqual(manifest.stat().st_mtime_ns, before_mtime)


if __name__ == "__main__":
    unittest.main()
