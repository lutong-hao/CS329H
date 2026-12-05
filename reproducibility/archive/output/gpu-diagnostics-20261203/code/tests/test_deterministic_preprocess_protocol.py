"""Reject cached strict geometry made before deterministic CPU preprocessing."""
from dataclasses import replace
import json
from pathlib import Path
import tempfile
import unittest

import torch

from distillation.config import Config, fingerprint, protocol, write_json
from distillation.dpo import cached_preferences
from distillation.prepare import initialize_output


# Hashes recorded from source commit 80b2f3a5, before CPU resize was introduced.
# Include all protocol-version branches so later variants cannot mask the bump.
CASES = (
    (Config(), 3,
     "b2e9e0e8154c0eb3b1f25e159123a355b4c63d977cde95ff0ce227138c88a647",
     "1c2f4d8668f76f8d9e81c8045743cc7a119c00429c2bcbb24be7776a83ac89f4"),
    (Config(teacher_source="cached_comparisons", geometry_anchors="balanced"), 3,
     "fb85298a5c615bc66c5af484c0fac5be5868c317bdf8aa22f16bc996a8e9a12d",
     "3ad61b62c09e7367f868acfc107a1692b603a2d4246188d8bb3071eb5c6b11f4"),
    (Config(teacher_source="cached_comparisons", geometry_anchors="balanced_fill",
            variable_teacher_samples=True), 4,
     "3a3f50e43edceaebd2faf71265fb26a97ffb7efeac56cd8315ca90fc736156a6",
     "a39a727f76b51745d325bb65d77a82cf9860f084785bfce71a257eba1c79cd80"),
    (Config(teacher_source="cached_comparisons", teacher_image_policy="student_resolution"), 5,
     "c02f5a83195fa43258cd0375b0aff7fcbfd1fbd559cdcb9977bfa2cba78464b0",
     "4b7b18e6bd946496d15da000768c930133a674e2a7bb6aa3b1cf60d686ca7b42"),
    (Config(teacher_source="cached_comparisons", geometry_anchors="balanced_fill",
            variable_teacher_samples=True, teacher_image_policy="student_resolution"), 5,
     "47041b77559e723fa0d24d782e19b7efe7b6325884364c92923a68605d7cab0f",
     "d6e3b1f6c9d53b0792cb2a72cac01ab34d03085734eb8131f2650f8fed4709e2"),
)
PROMPTS = ["test prompt"]
OLD_PREPROCESS = "torch-bicubic-antialias-center-crop-float32-v1"
NEW_PREPROCESS = "torch-bicubic-antialias-center-crop-float32-deterministic-cpu-v2"


def old_strict_protocol(cfg, old_version):
    # The hash assertions below pin this reconstruction to the actual old code.
    return dict(protocol(cfg, PROMPTS), version=old_version,
                strict_numerics=True, numerical_policy_version=1,
                preprocess=OLD_PREPROCESS)


class DeterministicPreprocessProtocolTests(unittest.TestCase):
    def test_nonstrict_fingerprints_unchanged_and_all_strict_variants_invalidated(self):
        for cfg, old_version, legacy_hash, old_strict_hash in CASES:
            with self.subTest(config=cfg):
                legacy = protocol(cfg, PROMPTS)
                self.assertEqual(fingerprint(legacy), legacy_hash)
                self.assertEqual(legacy["preprocess"], OLD_PREPROCESS)
                self.assertNotIn("strict_numerics", legacy)
                old = old_strict_protocol(cfg, old_version)
                self.assertEqual(fingerprint(old), old_strict_hash)
                current = protocol(replace(cfg, strict_numerics=True), PROMPTS)
                self.assertEqual(current["version"], 6)
                self.assertEqual(current["preprocess"], NEW_PREPROCESS)
                self.assertTrue(current["strict_numerics"])
                self.assertEqual(current["numerical_policy_version"], 1)
                self.assertNotEqual(fingerprint(current), old_strict_hash)
                for key in legacy.keys() - {"version", "preprocess"}:
                    self.assertEqual(current[key], legacy[key])

    def test_output_cache_rejects_old_strict_protocol_without_rewriting_it(self):
        for cfg, old_version, _, _ in CASES:
            with self.subTest(config=cfg), tempfile.TemporaryDirectory() as temp:
                current_cfg = replace(cfg, output=temp, strict_numerics=True)
                path = Path(temp) / "protocol.json"
                write_json(path, old_strict_protocol(cfg, old_version))
                before = path.read_bytes()
                with self.assertRaisesRegex(ValueError, "Cache protocol changed"):
                    initialize_output(current_cfg, PROMPTS)
                self.assertEqual(path.read_bytes(), before)
                fresh_cfg = replace(current_cfg, output=str(Path(temp) / "fresh"))
                initialize_output(fresh_cfg, PROMPTS)
                initialize_output(fresh_cfg, PROMPTS)
                self.assertEqual(json.loads((Path(fresh_cfg.output) / "protocol.json").read_text()),
                                 protocol(current_cfg, PROMPTS))

    def test_cached_preference_consumer_rejects_old_strict_geometry(self):
        cfg = Config(teacher_source="cached_comparisons")
        old = old_strict_protocol(cfg, 3)
        current = protocol(replace(cfg, strict_numerics=True), PROMPTS)
        scores = torch.tensor([[22., 21.]])
        rows = [{"split": "train", "prompt_id": "prompt0"}]
        bank = {"scores": scores, "train_mask": torch.tensor([True])}
        geometry = {"protocol": old, "protocol_hash": fingerprint(old), "teacher_scores": scores}
        with self.assertRaisesRegex(ValueError, "Cached geometry protocol mismatch"):
            cached_preferences(rows, bank, geometry, current)
        geometry.update(protocol=current, protocol_hash=fingerprint(current))
        self.assertEqual(cached_preferences(rows, bank, geometry, current)[0]["winner"], 0)


if __name__ == "__main__":
    unittest.main()
