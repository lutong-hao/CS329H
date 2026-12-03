"""CPU integration checks against the original project's actual generator/parser."""
import contextlib
import io
import json
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest import mock

from PIL import Image

from distillation import expand_pairs as expansion

ORIGINAL = Path(__file__).resolve().parents[2]


@unittest.skipUnless((ORIGINAL / "scripts/prepare_prompts.py").is_file()
                     and (ORIGINAL / "scripts/generate.py").is_file(),
                     "Expansion integration requires the adjacent original project scripts")
class ExpandPairsTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name).resolve()
        self.original, self.source, self.output = (self.root / name for name in ("original", "source", "plan"))
        (self.original / "scripts").mkdir(parents=True)
        for name in ("prepare_prompts.py", "generate.py"):
            shutil.copyfile(ORIGINAL / "scripts" / name, self.original / "scripts" / name)
        self.parser = expansion.module(self.original / "scripts/prepare_prompts.py", "test_prompt_parser")
        self.generator = expansion.module(self.original / "scripts/generate.py", "test_generator")
        self.write_json(self.original / "configs/pilot.json", dict(seed=329,
            models={"teacher": expansion.TEACHER}, generation={**expansion.GENERATION, "samples_per_prompt": 4}))
        old, splits = [], {"train": [], "validation": [], "test": []}
        for i in range(550):
            split = "train" if i < 500 else "heldout"
            prompt = f"Original prompt {i}"
            paths, hashes = [], []
            for sample in range(2):
                name = f"images/{i}-{sample}.png"
                path = self.source / "data" / name
                self.save_image(path, 2 * i + sample)
                paths.append(name)
                hashes.append(expansion.digest(path))
            old.append(dict(prompt=prompt, prompt_id=i, images=paths, image_sha256=hashes,
                uids=[f"original-{i}-{j}" for j in range(2)], split=split, winner=None,
                source="generated_sdxl_1.0", generators=["stable-diffusion-xl-base-1.0"] * 2,
                provenance={"model": {"id": expansion.MODEL, "role": "teacher", "resolved_revision": expansion.REVISION},
                    "generation": {**expansion.GENERATION, "samples_per_prompt": 4, "seed": 329, "eta": 0.0,
                        **{k: expansion.TEACHER[k] for k in ("height", "width", "num_inference_steps", "guidance_scale")}},
                    "sample_indices": [0, 1]}))
            pilot_split = "train" if split == "train" else "validation"
            splits[pilot_split].append(dict(prompt=prompt, prompt_id=self.parser.prompt_id(prompt), split=pilot_split))
        splits["test"] = [dict(prompt="Official test selected", prompt_id=self.parser.prompt_id("Official test selected"), split="test")]
        for split, rows in splits.items():
            self.write_rows(self.original / f"data/prompts/pilot/{split}.jsonl", rows)
        self.write_rows(self.source / "data/comparisons.jsonl", old)
        self.write_json(self.original / "data/hpdv3/train.json", [
            *[r["prompt"] for r in old], "Official test selected", "Official test unselected",
            "External eval", "ＦＲＥＳＨ   zero", "fresh zero", "Fresh one", "Fresh two", "Fresh three"])
        self.write_json(self.original / "data/hpdv3/test.json", ["Official test selected", "Official test unselected"])
        self.exclude = self.original / "external.jsonl"
        self.write_rows(self.exclude, [{"prompt": "EXTERNAL   EVAL"}])

    def write_json(self, path, value):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(expansion.encoded(value))

    def write_rows(self, path, rows):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(expansion.jsonl(rows))

    def save_image(self, path, color):
        path.parent.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (4, 4), (color % 256, color // 256 % 256, color // 65536)).save(path)

    def prepare(self, output=None):
        with contextlib.redirect_stdout(io.StringIO()):
            return expansion.prepare(self.original, self.source, output or self.output,
                target_pairs=503, shard_prompts=2, exclude=[self.exclude])

    def complete_shards(self):
        _, plan = expansion.load_plan(self.output)
        for shard in plan["shards"]:
            item = expansion.get_shard(self.output, shard["index"])
            args = self.generator.parse_args(["--config", str(item["config"]), "--model", "teacher",
                "--split", "train", "--prompts", str(item["prompts"]), "--output-dir", str(item["output"]), "--samples-per-prompt", "2"])
            spec, prompts = self.generator.build_spec(args)
            metadata = self.generator.sample_requests(spec, prompts)
            for index, row in enumerate(metadata):
                path = item["output"] / row["file_name"]
                self.save_image(path, 10000 + shard["index"] * 20 + index)
                row.update(model_revision=expansion.REVISION, image_sha256=expansion.digest(path), nsfw_content_detected=None)
            self.write_rows(item["output"] / "metadata.jsonl", metadata)
            self.write_json(item["output"] / "run.json", {**spec,
                "model": {**spec["model"], "resolved_revision": expansion.REVISION},
                "status": "complete", "completed_samples": len(metadata)})

    def collect(self):
        with contextlib.redirect_stdout(io.StringIO()):
            return expansion.collect(self.output)

    def test_selection_excludes_all_old_splits_full_test_and_external_with_deterministic_shards(self):
        first = self.prepare()
        second_output = self.root / "same-selection"
        second = self.prepare(second_output)
        self.assertEqual(first, second)
        self.assertEqual([s["prompt_count"] for s in first["shards"]], [2, 1])
        selected = []
        for shard in first["shards"]:
            self.assertEqual((self.output / shard["prompts"]).read_bytes(), (second_output / shard["prompts"]).read_bytes())
            selected.extend(expansion.read_rows(self.output / shard["prompts"]))
        self.assertEqual(len({r["prompt_id"] for r in selected}), 3)
        self.assertTrue(all(expansion.prompt_key(r["prompt"]).startswith("fresh") for r in selected))
        old = expansion.read_rows(self.output / "preserved-comparisons.jsonl")
        self.assertEqual([r["split"] for r in old], ["train"] * 500 + ["heldout"] * 50)
        self.assertTrue(all(Path(p).is_absolute() for r in old for p in r["images"]))
        self.assertTrue(all(r["label"] is None for r in old))

    def test_identical_prepare_is_safe_but_configuration_and_artifact_tampering_fail(self):
        self.prepare()
        before = (self.output / "plan.json").read_bytes()
        self.prepare()
        self.assertEqual(before, (self.output / "plan.json").read_bytes())
        with self.assertRaisesRegex(ValueError, "Existing plan differs"):
            expansion.prepare(self.original, self.source, self.output, target_pairs=504, shard_prompts=2, exclude=[self.exclude])
        (self.output / "prompt-shards/shard-000.jsonl").write_text("{}\n")
        with self.assertRaisesRegex(ValueError, "artifact SHA256"):
            expansion.get_shard(self.output, 0)

    def test_source_script_drift_and_old_test_leakage_fail(self):
        self.prepare()
        with (self.original / "scripts/generate.py").open("a") as stream:
            stream.write("\n# changed\n")
        with self.assertRaisesRegex(ValueError, "Original source SHA256"):
            expansion.get_shard(self.output, 0)
        self.write_json(self.original / "data/hpdv3/test.json", ["Original prompt 0"])
        with self.assertRaisesRegex(ValueError, "overlap the official test"):
            self.prepare(self.root / "new")

    def test_preserved_generation_recipe_and_duplicate_images_are_rejected(self):
        path = self.source / "data/comparisons.jsonl"
        rows = expansion.read_rows(path)
        rows[0]["provenance"]["generation"]["guidance_scale"] = 7.5
        self.write_rows(path, rows)
        with self.assertRaisesRegex(ValueError, "generation settings differ"):
            self.prepare()
        rows[0]["provenance"]["generation"]["guidance_scale"] = 5.0
        rows[1]["images"][0] = rows[0]["images"][0]
        rows[1]["image_sha256"][0] = rows[0]["image_sha256"][0]
        self.write_rows(path, rows)
        with self.assertRaisesRegex(ValueError, "Duplicate image"):
            self.prepare()

    def test_collect_requires_all_shards_and_preserves_old_rows_and_all_hashes(self):
        self.prepare()
        with self.assertRaisesRegex(ValueError, "missing or incomplete"):
            self.collect()
        self.assertFalse((self.output / "manifest.jsonl").exists())
        self.complete_shards()
        manifest = self.collect()
        rows = expansion.read_rows(manifest)
        old = expansion.read_rows(self.output / "preserved-comparisons.jsonl")
        self.assertEqual(rows[:500], old[:500])
        self.assertEqual(rows[-50:], old[-50:])
        self.assertEqual([r["split"] for r in rows], ["train"] * 503 + ["heldout"] * 50)
        before = manifest.read_bytes()
        self.collect()
        self.assertEqual(before, manifest.read_bytes())
        self.assertEqual(expansion.read_json(self.output / "provenance.json")["manifest_sha256"], expansion.digest(manifest))
        self.assertEqual(len(list((self.output / "teacher-shards").rglob("*.png"))), 6)

    def test_collect_rejects_wrong_seed_model_and_duplicate_pixels(self):
        self.prepare()
        self.complete_shards()
        path = self.output / "teacher-shards/shard-000/metadata.jsonl"
        original = expansion.read_rows(path)
        changed = json.loads(json.dumps(original))
        changed[0]["seed"] += 1
        self.write_rows(path, changed)
        with self.assertRaisesRegex(ValueError, "Metadata mismatch"):
            self.collect()
        self.write_rows(path, original)
        run_path = path.parent / "run.json"
        run = expansion.read_json(run_path)
        run["model"]["resolved_revision"] = "b" * 40
        for row in original:
            row["model_revision"] = "b" * 40
        self.write_rows(path, original)
        self.write_json(run_path, run)
        with self.assertRaisesRegex(ValueError, "revision differs"):
            self.collect()
        self.complete_shards()
        original = expansion.read_rows(path)
        old = expansion.read_rows(self.output / "preserved-comparisons.jsonl")[0]
        shutil.copyfile(old["images"][0], path.parent / original[0]["file_name"])
        original[0]["image_sha256"] = old["image_sha256"][0]
        self.write_rows(path, original)
        with self.assertRaisesRegex(ValueError, "image overlap"):
            self.collect()

    def test_collect_revalidates_preserved_images_and_generate_uses_unchanged_generator(self):
        self.prepare()
        with mock.patch.object(expansion.subprocess, "run") as run:
            expansion.generate(self.output, 1, dry_run=True)
        args = run.call_args.args[0]
        self.assertEqual(args[0], expansion.sys.executable)
        self.assertEqual(args[1], str(self.original / "scripts/generate.py"))
        self.assertEqual(args[-1], "--dry-run")
        self.assertIn(str(self.output / "prompt-shards/shard-001.jsonl"), args)
        old = expansion.read_rows(self.output / "preserved-comparisons.jsonl")[0]
        Path(old["images"][0]).write_bytes(b"corrupt")
        with self.assertRaisesRegex(ValueError, "Image SHA256"):
            self.collect()


if __name__ == "__main__":
    unittest.main()
