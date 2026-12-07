"""Guardrails against train/test leakage and resuming a different experiment."""

from copy import deepcopy
import hashlib
import importlib.util
import json
from pathlib import Path
import struct
import sys
import tempfile
import unittest
from unittest.mock import patch
import zlib


SCRIPT = Path(__file__).resolve().parents[1] / "scripts/train_sft.py"
SPEC = importlib.util.spec_from_file_location("train_sft", SCRIPT)
training = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(training)


def png_bytes(value: int) -> bytes:
    def chunk(kind: bytes, body: bytes) -> bytes:
        return struct.pack(">I", len(body)) + kind + body + struct.pack(">I", zlib.crc32(kind + body))
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", 2, 2, 8, 2, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress((b"\0" + bytes([value, 50, 100]) * 2) * 2)) + chunk(b"IEND", b""))


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


class TrainingDatasetTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.cache = self.root / "teacher_train"
        self.cache.mkdir()
        self.validation = self.root / "validation.jsonl"
        self.test = self.root / "test.jsonl"
        self.teacher = "stabilityai/stable-diffusion-xl-base-1.0"
        self.revision = "a" * 40
        self.rows = []
        for index in range(2):
            content = png_bytes(index)
            file_name = f"image-{index}.png"
            (self.cache / file_name).write_bytes(content)
            self.rows.append({
                "file_name": file_name, "text": "A red kite in the sky", "prompt_id": "train-001",
                "split": "train", "seed": 329 + index, "sample_index": index,
                "model_role": "teacher", "model_id": self.teacher, "model_revision": self.revision,
                "lora_sha256": None, "image_sha256": hashlib.sha256(content).hexdigest(),
                "nsfw_content_detected": None,
            })
        self.run = {
            "schema_version": 1, "status": "complete", "expected_samples": 2, "completed_samples": 2,
            "selected_prompts": 1, "model": {"role": "teacher", "id": self.teacher,
                "requested_revision": "main", "resolved_revision": self.revision},
            "split": "train", "generation": {"samples_per_prompt": 2}, "lora": None,
        }
        self.config = {"seed": 329, "models": {"teacher": {"id": self.teacher},
                       "student": {"id": "stable-diffusion-v1-5/stable-diffusion-v1-5", "revision": "main"}},
                       "sft": dict(training.SFT_DEFAULTS)}
        write_jsonl(self.validation, [{"prompt_id": "val-001", "prompt": "A wooden bridge", "split": "validation"}])
        write_jsonl(self.test, [{"prompt_id": "test-001", "prompt": "A green mountain", "split": "test"}])
        self.save_cache()

    def save_cache(self):
        write_jsonl(self.cache / "metadata.jsonl", self.rows)
        (self.cache / "run.json").write_text(json.dumps(self.run), encoding="utf-8")

    def validate(self, **kwargs):
        return training.validate_dataset(self.cache, self.validation, self.test, self.teacher,
                                         verify_images=kwargs.pop("verify_images", False), **kwargs)

    def test_valid_complete_teacher_cache(self):
        result = self.validate()
        self.assertEqual(result["samples"], 2)
        self.assertEqual(result["prompts"], 1)
        self.assertEqual(len(result["sha256"]), 64)

    def test_rejects_prompt_leakage_after_whitespace_and_case_normalization(self):
        write_jsonl(self.test, [{"prompt_id": "different-id", "prompt": "  A RED   kite\nin the sky  ", "split": "test"}])
        with self.assertRaisesRegex(ValueError, "overlaps validation/test"):
            self.validate()

    def test_rejects_prompt_id_leakage_even_with_different_text(self):
        write_jsonl(self.validation, [{"prompt_id": "train-001", "prompt": "Different text", "split": "validation"}])
        with self.assertRaisesRegex(ValueError, "overlaps validation/test"):
            self.validate()

    def test_rejects_unicode_compatibility_prompt_leakage(self):
        write_jsonl(self.test, [{"prompt_id": "different-id", "prompt": "Ａ red kite in the sky", "split": "test"}])
        with self.assertRaisesRegex(ValueError, "overlaps validation/test"):
            self.validate()

    def test_rejects_wrong_pinned_teacher_revision(self):
        with self.assertRaisesRegex(ValueError, "configured immutable revision"):
            self.validate(teacher_revision="b" * 40)

    def test_rejects_overlap_between_validation_and_test(self):
        write_jsonl(self.test, [{"prompt_id": "new-id", "prompt": "A WOODEN  bridge", "split": "test"}])
        with self.assertRaisesRegex(ValueError, "Validation and test manifests overlap"):
            self.validate()

    def test_rejects_wrong_training_source(self):
        for field, value in (("model_role", "student"), ("split", "test"), ("model_revision", "b" * 40),
                             ("lora_sha256", "c" * 64)):
            with self.subTest(field=field):
                original = self.rows[0][field]
                self.rows[0][field] = value
                self.save_cache()
                with self.assertRaises(ValueError):
                    self.validate()
                self.rows[0][field] = original

    def test_rejects_incomplete_run_even_when_images_exist(self):
        self.run["status"] = "running"
        self.save_cache()
        with self.assertRaisesRegex(ValueError, "incomplete"):
            self.validate()

    def test_rejects_sample_count_mismatch(self):
        self.run["expected_samples"] = 3
        self.save_cache()
        with self.assertRaisesRegex(ValueError, "sample counts"):
            self.validate()

    def test_rejects_missing_or_unexpected_sample_indices(self):
        self.rows[1]["sample_index"] = 2
        self.save_cache()
        with self.assertRaisesRegex(ValueError, "prompt/sample pairs"):
            self.validate()

    def test_rejects_duplicate_sample(self):
        self.rows[1]["sample_index"] = 0
        self.save_cache()
        with self.assertRaisesRegex(ValueError, "duplicate prompt/sample"):
            self.validate()

    def test_rejects_duplicate_image_paths(self):
        self.rows[1]["file_name"] = self.rows[0]["file_name"]
        self.save_cache()
        with self.assertRaisesRegex(ValueError, "duplicate image path"):
            self.validate()

    def test_rejects_corrupted_image_bytes(self):
        (self.cache / self.rows[0]["file_name"]).write_bytes(b"different bytes")
        with self.assertRaisesRegex(ValueError, "SHA256 mismatch"):
            self.validate()

    def test_rejects_untracked_images_that_imagefolder_would_load(self):
        (self.cache / "unlisted.png").write_bytes(png_bytes(20))
        with self.assertRaisesRegex(ValueError, "Unlisted image"):
            self.validate()

    def test_rejects_unsafe_samples_without_silently_filtering(self):
        self.rows[0]["nsfw_content_detected"] = True
        self.save_cache()
        with self.assertRaisesRegex(ValueError, "unsafe-flagged"):
            self.validate()

    def test_rejects_path_escape(self):
        (self.root / "outside.png").write_bytes(png_bytes(20))
        self.rows[0]["file_name"] = "../outside.png"
        self.save_cache()
        with self.assertRaisesRegex(ValueError, "relative image path"):
            self.validate()

    @unittest.skipUnless(importlib.util.find_spec("PIL"), "Pillow not installed in minimal test environment")
    def test_real_launch_validates_image_decoding(self):
        self.assertEqual(self.validate(verify_images=True)["samples"], 2)
        content = b"not actually an image"
        (self.cache / self.rows[0]["file_name"]).write_bytes(content)
        self.rows[0]["image_sha256"] = hashlib.sha256(content).hexdigest()
        self.save_cache()
        with self.assertRaisesRegex(ValueError, "cannot be decoded"):
            self.validate(verify_images=True)

    def test_dry_run_is_offline_and_creates_no_output(self):
        config_path = self.root / "config.json"
        config_path.write_text(json.dumps(self.config), encoding="utf-8")
        trainer = self.root / "trainer.py"
        trainer.write_text("# Placeholder for command construction only\n", encoding="utf-8")
        (self.root / "source.json").write_text(json.dumps({"files": [{"file": trainer.name,
            "sha256": training.digest_file(trainer)}]}), encoding="utf-8")
        output = self.root / "sft"
        with patch.object(training, "TRAINER", trainer), patch.object(training.subprocess, "run") as launch:
            result = training.main(["--config", str(config_path), "--dataset-dir", str(self.cache),
                "--validation-prompts", str(self.validation), "--test-prompts", str(self.test),
                "--output-dir", str(output), "--dry-run", "--max-train-steps", "2"])
        self.assertEqual(result, 0)
        launch.assert_not_called()
        self.assertFalse(output.exists())

    @unittest.skipUnless(importlib.util.find_spec("PIL"), "Pillow not installed in minimal test environment")
    def test_completed_sft_reuse_preserves_manifest_and_avoids_training_or_cuda(self):
        self.config["models"]["student"]["revision"] = "b" * 40
        config_path = self.root / "config.json"
        config_path.write_text(json.dumps(self.config), encoding="utf-8")
        trainer = self.root / "trainer.py"
        trainer.write_text("# placeholder trainer\n", encoding="utf-8")
        (self.root / "source.json").write_text(json.dumps({"files": [{"file": trainer.name,
            "sha256": training.digest_file(trainer)}]}), encoding="utf-8")
        output = self.root / "sft"
        output.mkdir()
        adapter = output / "pytorch_lora_weights.safetensors"
        adapter.write_bytes(b"test final adapter")
        spec = {
            "config": self.config, "settings": training.training_settings(self.config), "dataset": self.validate(),
            "held_out_manifests": {"validation_sha256": training.digest_file(self.validation),
                                   "test_sha256": training.digest_file(self.test)},
            "student": {"id": self.config["models"]["student"]["id"], "requested_revision": "b" * 40,
                        "resolved_revision": "b" * 40, "variant": None},
            "trainer_sha256": training.digest_file(trainer), "runtime_versions": training.runtime_versions(),
            "preprocessing": {"center_crop": True, "random_flip": False},
        }
        manifest = {"schema_version": 1, "status": "complete", "returncode": 0, "spec": spec,
                    "spec_sha256": training.digest_json(spec), "lora_sha256": training.digest_file(adapter)}
        manifest_path = output / training.RUN_FILE
        manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
        original_bytes = manifest_path.read_bytes()
        original_mtime = manifest_path.stat().st_mtime_ns
        argv = ["--config", str(config_path), "--dataset-dir", str(self.cache),
                "--validation-prompts", str(self.validation), "--test-prompts", str(self.test),
                "--output-dir", str(output)]
        with patch.object(training, "TRAINER", trainer), patch.object(training.subprocess, "run") as launch, \
                patch.dict(sys.modules, {"torch": None, "huggingface_hub": None}):
            self.assertEqual(training.main(argv), 0)
            self.assertEqual(training.main(argv + ["--dry-run"]), 0)
            launch.assert_not_called()
            self.assertEqual(manifest_path.read_bytes(), original_bytes)
            self.assertEqual(manifest_path.stat().st_mtime_ns, original_mtime)
            with self.assertRaisesRegex(ValueError, "specification changed"):
                training.main(argv + ["--max-train-steps", "2000"])
            adapter.write_bytes(b"corrupted adapter")
            with self.assertRaisesRegex(ValueError, "adapter checksum mismatch"):
                training.main(argv)


class TrainingCommandAndResumeTests(unittest.TestCase):
    def setUp(self):
        self.config = {"seed": 329, "models": {"student": {"id": "student-id", "revision": "main"}}, "sft": {}}

    def test_command_trains_student_on_pixels_and_does_not_augment_direction_or_publish(self):
        command = training.build_command(self.config, training.training_settings(self.config, 2),
            Path("teacher train"), Path("sft run"), "a" * 40)
        self.assertEqual(command[command.index("--pretrained_model_name_or_path") + 1], "student-id")
        self.assertEqual(command[command.index("--revision") + 1], "a" * 40)
        self.assertIn("--center_crop", command)
        self.assertNotIn("--random_flip", command)
        self.assertNotIn("--push_to_hub", command)
        self.assertNotIn("--validation_prompt", command)
        self.assertEqual(command[command.index("--report_to") + 1], "tensorboard")
        self.assertEqual(command[command.index("--max_train_steps") + 1], "2")
        self.assertEqual(command[command.index("--train_data_dir") + 1], str(Path("teacher train").resolve()))

    def test_rejects_invalid_settings_and_typos(self):
        for values in ({"rank": 0}, {"max_train_steps": -1}, {"resolution": 513},
                       {"learning_rate": float("nan")}, {"mixed_precision": "invalid"},
                       {"random_flip": True}, {"dataloader_num_workers": -1}):
            with self.subTest(values=values), self.assertRaises(ValueError):
                training.training_settings({**self.config, "sft": values})

    def test_resume_rejects_changed_dataset_or_base_revision(self):
        spec = {"dataset": {"sha256": "a"}, "student": {"resolved_revision": "b"}}
        training.validate_resume_spec({"spec": spec}, deepcopy(spec))
        for key in spec:
            changed = deepcopy(spec)
            changed[key] = {"different": True}
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, "specification changed"):
                training.validate_resume_spec({"spec": spec}, changed)

    def test_completed_run_reuse_requires_completion_spec_checksum_and_adapter(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            adapter = output / "pytorch_lora_weights.safetensors"
            adapter.write_bytes(b"adapter")
            spec = {"dataset": {"sha256": "training-data"}}
            saved = {"schema_version": 1, "status": "complete", "returncode": 0, "spec": spec,
                     "spec_sha256": training.digest_json(spec), "lora_sha256": training.digest_file(adapter)}
            training.validate_completed_run(output, saved, spec)
            for field, value in (("status", "failed"), ("returncode", 1), ("spec_sha256", "wrong"),
                                 ("lora_sha256", None), ("lora_sha256", "a" * 64)):
                with self.subTest(field=field, value=value), self.assertRaises(ValueError):
                    training.validate_completed_run(output, {**saved, field: value}, spec)
            adapter.unlink()
            with self.assertRaisesRegex(ValueError, "missing its final adapter"):
                training.validate_completed_run(output, saved, spec)

    def test_resume_refuses_silent_restart_and_overwrite(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            self.assertIsNone(training.resolve_checkpoint(output, None))
            (output / training.RUN_FILE).write_text("{}")
            with self.assertRaisesRegex(ValueError, "nonempty"):
                training.resolve_checkpoint(output, None)
            with self.assertRaisesRegex(ValueError, "No checkpoint"):
                training.resolve_checkpoint(output, "latest")
            checkpoint = output / "checkpoint-20"
            checkpoint.mkdir()
            with self.assertRaisesRegex(ValueError, "empty"):
                training.resolve_checkpoint(output, "latest")
            (checkpoint / "random_states_0.pkl").write_bytes(b"test placeholder")
            with self.assertRaisesRegex(ValueError, "incomplete"):
                training.resolve_checkpoint(output, "latest")
            for name in ("model.safetensors", "optimizer.bin", "scheduler.bin", "pytorch_lora_weights.safetensors"):
                (checkpoint / name).write_bytes(b"test placeholder")
            self.assertEqual(training.resolve_checkpoint(output, "latest"), "checkpoint-20")
            self.assertEqual(training.resolve_checkpoint(output, str(checkpoint)), "checkpoint-20")
            with self.assertRaisesRegex(ValueError, "within this output"):
                training.resolve_checkpoint(output, "/tmp/checkpoint-999")

    def test_rejects_modified_vendor_source(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            trainer = root / "trainer.py"
            trainer.write_text("# trainer\n")
            (root / "source.json").write_text(json.dumps({"files": [{"file": trainer.name,
                "sha256": training.digest_file(trainer)}]}))
            training.verify_trainer(trainer)
            trainer.write_text("# modified\n")
            with self.assertRaisesRegex(ValueError, "checksum differs"):
                training.verify_trainer(trainer)


if __name__ == "__main__":
    unittest.main()
