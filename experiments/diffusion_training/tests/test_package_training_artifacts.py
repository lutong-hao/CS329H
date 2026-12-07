"""Focused publication-receipt tests using temporary synthetic artifacts only."""
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from scripts import package_training_artifacts as packager


class TrainingArtifactPackageTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.repo = Path(self.temporary.name)

    def write_inventory(self, status="collected", session="001"):
        contents = {
            "generated-test/summary.json": b"{}",
            "generated-test/train.jsonl": b"{}\n",
            "cluster-logs/private-scheduler-label.out": b"log\n",
        }
        for relative, data in contents.items():
            path = self.repo / "output" / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
        inventory = {
            "status": status,
            "checkpoint_mode": "final",
            "remote": "private-user@example.invalid",
            "output_root": "/shared/private-project/output",
            "logs_root": "/shared/private-project/logs",
            "local_output": "/private/local-output",
            "unexpected_private_field": "PRIVATE_SENTINEL",
            "entries": [
                {"source": "output", "path": "generated-test/summary.json", "kind": "file", "bytes": 2},
                {"source": "output", "path": "generated-test/train.jsonl", "kind": "file", "bytes": 3},
                {"source": "logs", "path": "private-scheduler-label.out", "kind": "file", "bytes": 4},
                {"source": "output", "path": "generated-test/external-link", "kind": "symlink",
                 "target": "/shared/private-project/external-images"},
            ],
            "runs": [{"name": "generated-test", "omitted_checkpoints": ["checkpoint-000025", "checkpoint-000050"],
                      "private_run_detail": "PRIVATE_RUN_DETAIL"}],
            "errors": ["PRIVATE_ERROR_DETAIL"],
            "warnings": ["PRIVATE_WARNING_DETAIL"],
        }
        path = self.repo / "output" / ".collection" / session / "inventory.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(inventory))
        return path

    def test_missing_inventory_returns_none(self):
        self.assertIsNone(packager.collection_summary(self.repo))
        self.assertFalse((self.repo / "output").exists())

    def test_latest_active_inventory_rejects_packaging(self):
        self.write_inventory(session="001")
        for status in ("inventoried", "transferring"):
            with self.subTest(status=status):
                self.write_inventory(status=status, session="002")
                with self.assertRaisesRegex(ValueError, "active collection"):
                    packager.collection_summary(self.repo)

    def test_receipt_allowlist_counts_sizes_and_withholds_private_details(self):
        source = self.write_inventory()
        original = source.read_bytes()
        receipt = packager.collection_summary(self.repo)
        self.assertEqual(set(receipt), {
            "schema_version", "artifact_kind", "source", "private_original_sha256", "recorded_status",
            "local_size_verification", "selected_files", "size_matched_files", "selected_bytes",
            "checkpoint_mode", "runs", "scheduler_log_files", "intermediate_checkpoints_omitted",
            "inventory_error_count", "inventory_warning_count", "scope", "verification_limit",
        })
        self.assertEqual(receipt["artifact_kind"], "derived")
        self.assertEqual(receipt["private_original_sha256"], hashlib.sha256(original).hexdigest())
        self.assertEqual(receipt["recorded_status"], "collected")
        self.assertEqual(receipt["local_size_verification"], "passed")
        self.assertEqual(receipt["selected_files"], 3)
        self.assertEqual(receipt["size_matched_files"], 3)
        self.assertEqual(receipt["selected_bytes"], 9)
        self.assertEqual(receipt["runs"], ["generated-test"])
        self.assertEqual(receipt["scheduler_log_files"], 1)
        self.assertEqual(receipt["intermediate_checkpoints_omitted"], 2)
        self.assertEqual(receipt["inventory_error_count"], 1)
        self.assertEqual(receipt["inventory_warning_count"], 1)
        serialized = json.dumps(receipt)
        for private in ("private-user", "example.invalid", "/shared/", "/private/", "PRIVATE_",
                        "private-scheduler-label", "summary.json", "train.jsonl", str(self.repo)):
            self.assertNotIn(private, serialized)
        self.assertIn("does not claim remote content-hash verification", receipt["verification_limit"])
        self.assertEqual(source.read_bytes(), original)

    def test_missing_and_size_mismatched_local_files_make_receipt_partial(self):
        self.write_inventory()
        (self.repo / "output/generated-test/summary.json").unlink()
        (self.repo / "output/generated-test/train.jsonl").write_bytes(b"different size")
        receipt = packager.collection_summary(self.repo)
        self.assertEqual(receipt["recorded_status"], "collected")
        self.assertEqual(receipt["local_size_verification"], "partial")
        self.assertEqual(receipt["selected_files"], 3)
        self.assertEqual(receipt["size_matched_files"], 1)
        self.assertEqual(receipt["selected_bytes"], 9)

    def test_matching_size_symlink_is_not_verified_as_regular_file(self):
        self.write_inventory()
        path = self.repo / "output/generated-test/summary.json"
        target = self.repo / "other.json"
        target.write_bytes(path.read_bytes())
        path.unlink()
        path.symlink_to(target)
        receipt = packager.collection_summary(self.repo)
        self.assertEqual(receipt["local_size_verification"], "partial")
        self.assertEqual(receipt["size_matched_files"], 2)

    def test_checkpoint_config_and_excluded_weights_report_partial_category(self):
        source = self.repo / "source"
        checkpoint = source / "checkpoint-000100"
        checkpoint.mkdir(parents=True)
        config = b'{"updates": 100}\n'
        (checkpoint / "config.json").write_bytes(config)
        (checkpoint / "model.safetensors").write_bytes(b"synthetic weights")
        (checkpoint / "training-state.pt").write_bytes(b"synthetic optimizer state")
        (source / "geometry.pt").write_bytes(b"synthetic tensor")
        (source / "status.json").write_text('{"state": "complete"}\n')
        destination = self.repo / "bundle"
        packager.package(source, destination, "run", max_bytes=1024)
        manifest = json.loads((destination / "manifest.json").read_text())
        categories = manifest["requested_categories"]
        self.assertEqual(categories["checkpoints"]["status"], "partial")
        self.assertEqual(categories["checkpoints"]["included"], ["checkpoint-000100/config.json"])
        self.assertEqual(set(categories["checkpoints"]["excluded"]), {
            "checkpoint-000100/model.safetensors", "checkpoint-000100/training-state.pt",
        })
        self.assertEqual(categories["geometry_tensor"]["status"], "excluded")
        self.assertEqual(categories["status"]["status"], "present")
        self.assertEqual(categories["evaluation_report"]["status"], "missing")
        self.assertEqual((destination / "checkpoint-000100/config.json").read_bytes(), config)
        self.assertFalse((destination / "checkpoint-000100/model.safetensors").exists())
        self.assertFalse((destination / "checkpoint-000100/training-state.pt").exists())
        self.assertTrue((checkpoint / "model.safetensors").is_file())


if __name__ == "__main__":
    unittest.main()
