"""CPU checks for invocation timing without changing or hiding child execution."""
import hashlib
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from unittest.mock import patch

from cluster import time_command


class TimeCommandTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.run = self.root / "experiment"
        self.receipt = self.root / "timings/experiment/training-123.json"

    def invoke(self, code, probe=(None, ["GPU unavailable in CPU test."])):
        with patch.object(time_command, "probe_gpu", return_value=probe), redirect_stdout(io.StringIO()):
            return time_command.run_command(receipt=self.receipt, run=self.run, phase="benchmark",
                method="diffusion_dpo", scope="preparation_and_training", python=sys.executable,
                command=[sys.executable, "-c", code, str(self.run)])

    def test_child_can_create_run_and_receipt_counts_only_new_updates(self):
        self.run.mkdir()
        (self.run / "train.jsonl").write_text(json.dumps(dict(step=1, step_seconds=.001)) + "\n")
        code = """
import json, sys, time
from pathlib import Path
root = Path(sys.argv[1])
with (root / 'train.jsonl').open('a') as stream:
    stream.write(json.dumps(dict(step=2, step_seconds=.001)) + '\\n')
(root / 'dpo-config.json').write_text(json.dumps(dict(config=dict(
    updates=625, accumulation_steps=8, precision='fp32', student_resolution=256,
    comparison_manifest_sha256='a'*64, secret_path=str(root)))))
"""
        hardware = dict(name="Test GPU", visible_device_count=1, memory_gib=144,
                        torch_version="test", cuda_version="test")
        self.assertEqual(self.invoke(code, (hardware, [])), 0)
        record = json.loads(self.receipt.read_text())
        self.assertEqual(record["status"], "complete")
        self.assertEqual(record["exit_code"], 0)
        self.assertEqual(record["gpu"], hardware)
        self.assertEqual(record["run_identity"], hashlib.sha256(str(self.run.resolve()).encode()).hexdigest())
        self.assertEqual(record["comparison_manifest_sha256"], "a" * 64)
        self.assertEqual(record["settings"]["updates"], 625)
        self.assertEqual(record["updates"], dict(before_last_step=1, after_last_step=2,
            new_step_count=1, timed_step_count=1, recorded_update_seconds=.001))
        self.assertGreaterEqual(record["allocation_seconds"], record["child_wall_seconds"])
        self.assertGreaterEqual(record["unaccounted_child_seconds"], 0)
        self.assertNotIn(str(self.root), self.receipt.read_text())
        self.assertNotIn("secret_path", self.receipt.read_text())
        self.assertNotIn(code, self.receipt.read_text())

    def test_fresh_dpo_output_is_not_precreated_by_timing(self):
        code = """
from pathlib import Path
import sys
root = Path(sys.argv[1])
assert not root.exists(), 'Timing helper precreated DPO output'
root.mkdir()
"""
        self.assertEqual(self.invoke(code), 0)
        record = json.loads(self.receipt.read_text())
        self.assertEqual(record["status"], "complete")
        self.assertIsNone(record["gpu"])
        self.assertTrue(record["warnings"])

    def test_child_failure_is_preserved_and_never_reported_complete(self):
        self.assertEqual(self.invoke("raise SystemExit(7)"), 7)
        record = json.loads(self.receipt.read_text())
        self.assertEqual((record["status"], record["exit_code"]), ("failed", 7))
        self.assertFalse(self.run.exists())

    def test_existing_receipt_is_not_overwritten_and_child_does_not_run(self):
        self.receipt.parent.mkdir(parents=True)
        self.receipt.write_text("existing invocation")
        with self.assertRaises(FileExistsError):
            self.invoke("from pathlib import Path; import sys; Path(sys.argv[1]).mkdir()")
        self.assertEqual(self.receipt.read_text(), "existing invocation")
        self.assertFalse(self.run.exists())

    def test_receipt_inside_experiment_is_rejected_without_creating_directory(self):
        self.receipt = self.run / "timing.json"
        with self.assertRaisesRegex(ValueError, "outside"):
            self.invoke("raise SystemExit(0)")
        self.assertFalse(self.run.exists())

    def test_probe_failure_does_not_leak_error_details_or_claim_hardware(self):
        with patch.object(time_command.subprocess, "run", side_effect=subprocess.CalledProcessError(
                1, ["/private/path/python"], stderr="/private/path/secret")):
            gpu, warnings = time_command.probe_gpu(sys.executable)
        self.assertIsNone(gpu)
        self.assertEqual(len(warnings), 1)
        self.assertNotIn("/private/path", warnings[0])
        self.assertIn("does not establish", warnings[0])


if __name__ == "__main__":
    unittest.main()
