"""Check split leakage, reproducibility, provenance, and safe reruns without GPUs."""

import importlib.util
import hashlib
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest import mock


SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "prepare_prompts.py"
SPEC = importlib.util.spec_from_file_location("prepare_prompts", SCRIPT)
prepare = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(prepare)


class PromptSplitTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)

    def source(self, name, rows):
        path = self.root / name
        if path.suffix == ".json":
            path.write_text(json.dumps(rows), encoding="utf-8")
        elif path.suffix == ".jsonl":
            path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
        else:
            path.write_text("\n".join(rows) + "\n", encoding="utf-8")
        return path

    def outputs(self, train, test, train_count=2, validation_count=1, test_count=1, extra=()):
        args = prepare.parse_args([
            "--input", str(train), "--test-input", str(test),
            "--train-count", str(train_count), "--validation-count", str(validation_count),
            "--test-count", str(test_count), *extra,
        ])
        return prepare.create_outputs(args)

    def rows(self, outputs, split):
        return [json.loads(line) for line in outputs[f"{split}.jsonl"].decode().splitlines()]

    def test_unicode_whitespace_case_duplicates_and_all_test_prompts_are_reserved(self):
        train = self.source("train.json", [
            {"prompt": "ＣＡＴ  on\tmat"}, {"prompt": "cat on mat"},
            {"prompt": "Reserved bird"}, {"prompt": "reserved fish"},
            {"prompt": "sun"}, {"prompt": "moon"},
        ])
        test = self.source("test.jsonl", [{"prompt": "RESERVED   BIRD"}, {"prompt": "reserved fish"}])
        outputs = self.outputs(train, test)
        training = self.rows(outputs, "train") + self.rows(outputs, "validation")
        normalized = {prepare.normalize_prompt(row["prompt"]) for row in training}
        self.assertEqual(normalized, {"cat on mat", "sun", "moon"})
        self.assertEqual(len({row["prompt_id"] for row in training}), 3)
        manifest = json.loads(outputs["splits.json"])
        self.assertEqual(manifest["duplicate_overlap_counts"]["train_duplicate_rows"], 1)
        self.assertEqual(manifest["duplicate_overlap_counts"]["train_test_overlap_unique"], 2)
        self.assertEqual(prepare.prompt_id("  ＣＡＴ\ton mat "), prepare.prompt_id("cat on mat"))

    def test_source_order_does_not_change_selected_prompts_or_ids(self):
        values = ["alpha", "BETA", "beta", "gamma", "delta", "epsilon", "zeta"]
        test_values = ["held out one", "held out two", "held out three"]
        first = self.outputs(self.source("first.json", values), self.source("test1.txt", test_values))
        second = self.outputs(self.source("second.json", values[::-1]), self.source("test2.txt", test_values[::-1]))
        for split in ("train", "validation", "test"):
            self.assertEqual(first[f"{split}.jsonl"], second[f"{split}.jsonl"])

    def test_external_evaluation_exclusion_preserves_test_pool(self):
        train = self.source("train.txt", ["a", "b", "c", "external eval", "official test"])
        test = self.source("test.json", ["official test"])
        exclude = self.source("exclude.jsonl", ["EXTERNAL   EVAL", {"prompt": "Official Test"}])
        outputs = self.outputs(train, test, extra=["--exclude", str(exclude)])
        training = self.rows(outputs, "train") + self.rows(outputs, "validation")
        self.assertEqual({row["prompt"] for row in training}, {"a", "b", "c"})
        self.assertEqual(self.rows(outputs, "test")[0]["prompt"], "official test")
        manifest = json.loads(outputs["splits.json"])
        self.assertEqual(manifest["duplicate_overlap_counts"]["test_exclusion_overlap_unique_retained"], 1)
        self.assertEqual(len(manifest["inputs"]["exclude"][0]["sha256"]), 64)

    def test_insufficient_unique_training_or_test_prompts_fails(self):
        train = self.source("train.txt", ["a", "A", "b"])
        test = self.source("test.txt", ["x"])
        with self.assertRaisesRegex(ValueError, "only 2 remain"):
            self.outputs(train, test)
        with self.assertRaisesRegex(ValueError, "only 1"):
            self.outputs(train, test, train_count=1, validation_count=1, test_count=2)

    def test_invalid_json_prompt_does_not_silently_disappear(self):
        source = self.source("invalid.json", [{"prompt": "valid"}, {"prompt": "  "}])
        with self.assertRaisesRegex(ValueError, "row 2"):
            prepare.read_source(source)

    def test_streamed_json_survives_every_small_chunk_boundary(self):
        rows = [
            {"prompt": 'A café with a \\"quoted\\" sign ☕', "metadata": {"numbers": [1, 23, 4.56e7], "valid": True}},
            "A tab\tand a line\nbreak",
            {"prompt": "雪の山", "unused": [None, {"quoted": "braces } ] and escaped \\\""}]},
        ]
        for ensure_ascii in (True, False):
            encoded = " \n " + json.dumps(rows, ensure_ascii=ensure_ascii) + "\t\n"
            for chunk_size in range(1, 65):
                with self.subTest(ensure_ascii=ensure_ascii, chunk_size=chunk_size):
                    actual = list(prepare.iter_json_array(io.StringIO(encoded), chunk_size=chunk_size))
                    self.assertEqual(actual, rows)

    def test_streamed_empty_and_malformed_arrays(self):
        for text in ("[]", " \n [  \t ] \n "):
            self.assertEqual(list(prepare.iter_json_array(io.StringIO(text), chunk_size=1)), [])
        for text in ("", " ", "[", '["valid"', '[{"prompt": "valid"}',
                     '["valid",]', '["valid" "missing comma"]', '["valid"] {}',
                     "{}", "[null]", '["invalid\\q"]', '[{"prompt": ]'):
            for chunk_size in (1, 3, 64):
                with self.subTest(text=text, chunk_size=chunk_size):
                    with self.assertRaises(ValueError):
                        list(prepare.iter_json_array(io.StringIO(text), chunk_size=chunk_size))

    def test_streamed_json_has_a_bound_on_malformed_record_buffering(self):
        with self.assertRaisesRegex(ValueError, "oversized JSON row"):
            list(prepare.iter_json_array(io.StringIO('["' + "x" * 1000), chunk_size=8, max_row_chars=32))
        with self.assertRaisesRegex(ValueError, "row exceeds"):
            list(prepare.iter_json_array(io.StringIO('["' + "x" * 40 + '"]'), chunk_size=128, max_row_chars=32))

    def test_large_pair_metadata_is_streamed_and_hash_includes_original_bytes(self):
        source = self.root / "pairs.json"
        # The unique-prompt dictionary stays small even when pair metadata is large.
        with source.open("w", encoding="utf-8-sig") as handle:
            handle.write("[")
            for index in range(1000):
                if index:
                    handle.write(",")
                json.dump({"prompt": f"Prompt {index % 10}", "unused_metadata": "x" * 2000}, handle)
            handle.write("]")
        expected_hash = hashlib.sha256(source.read_bytes()).hexdigest()
        with mock.patch.object(Path, "read_bytes", side_effect=AssertionError("Do not load the entire source")):
            grouped, info = prepare.read_source(source)
        self.assertEqual(len(grouped), 10)
        self.assertEqual(info["rows"], 1000)
        self.assertEqual(info["duplicate_rows"], 990)
        self.assertEqual(info["sha256"], expected_hash)

    def test_test_selection_does_not_change_with_training_count(self):
        train = self.source("train.txt", [f"train {number}" for number in range(20)])
        test = self.source("test.txt", [f"test {number}" for number in range(20)])
        first = self.outputs(train, test, train_count=2, test_count=5)
        second = self.outputs(train, test, train_count=10, test_count=5)
        self.assertEqual(first["test.jsonl"], second["test.jsonl"])

    def test_demo_is_disjoint_explicitly_labelled_and_safe_to_rerun(self):
        args = prepare.parse_args(["--demo"])
        outputs = prepare.create_outputs(args)
        manifest = json.loads(outputs["splits.json"])
        self.assertEqual(manifest["mode"], "demo")
        self.assertEqual(manifest["actual_counts"], {"train": 8, "validation": 4, "test": 4})
        all_rows = sum((self.rows(outputs, split) for split in ("train", "validation", "test")), [])
        self.assertEqual(len({row["prompt_id"] for row in all_rows}), 16)
        output_dir = self.root / "outputs"
        prepare.write_outputs(output_dir, outputs)
        timestamps = {path.name: path.stat().st_mtime_ns for path in output_dir.iterdir()}
        prepare.write_outputs(output_dir, outputs)
        self.assertEqual(timestamps, {path.name: path.stat().st_mtime_ns for path in output_dir.iterdir()})
        differing = dict(outputs)
        differing["test.jsonl"] = b"changed\n"
        with self.assertRaisesRegex(ValueError, "--overwrite"):
            prepare.write_outputs(output_dir, differing)
        self.assertEqual((output_dir / "test.jsonl").read_bytes(), outputs["test.jsonl"])
        prepare.write_outputs(output_dir, differing, overwrite=True)
        self.assertEqual((output_dir / "test.jsonl").read_bytes(), b"changed\n")

    def test_cli_dry_run_writes_nothing_and_real_mode_requires_test_input(self):
        output_dir = self.root / "not-created"
        result = subprocess.run([sys.executable, str(SCRIPT), "--demo", "--dry-run", "--output-dir", str(output_dir)], capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(json.loads(result.stdout)["mode"], "demo")
        self.assertFalse(output_dir.exists())
        missing_test = subprocess.run([sys.executable, str(SCRIPT), "--input", "train.json"], capture_output=True, text=True)
        self.assertNotEqual(missing_test.returncode, 0)
        self.assertIn("requires both --input and --test-input", missing_test.stderr)


if __name__ == "__main__":
    unittest.main()
