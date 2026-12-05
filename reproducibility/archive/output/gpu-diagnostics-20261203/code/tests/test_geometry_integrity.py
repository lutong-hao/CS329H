"""Receipt compatibility and pre-model validation for balanced geometry."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from distillation.config import Config
from distillation.integrity import digest, verify_geometry_receipt, verify_receipt


class GeometryIntegrityTests(unittest.TestCase):
    def test_balanced_requires_all_frozen_files_and_legacy_explicitly_allows_absence(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            legacy = Config(teacher_source='cached_comparisons')
            balanced = Config(teacher_source='cached_comparisons', geometry_anchors='balanced')
            fill = Config(teacher_source='cached_comparisons', geometry_anchors='balanced_fill',
                          variable_teacher_samples=True, teacher_samples=32, geometry_anchor_total=64)
            self.assertFalse(verify_geometry_receipt(root, legacy))
            with self.assertRaisesRegex(ValueError, 'Missing required integrity receipt'):
                verify_geometry_receipt(root, balanced)
            with self.assertRaisesRegex(ValueError, 'Missing required integrity receipt'):
                verify_geometry_receipt(root, fill)
            names = ('geometry.pt', 'comparison-features.pt', 'data/comparisons.jsonl')
            for name in names:
                path = root/name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(name.encode())
            receipt = root/'geometry-integrity.json'
            receipt.write_text(json.dumps({'sha256': {name: digest(root/name) for name in names[:-1]}}))
            with self.assertRaisesRegex(ValueError, 'Incomplete integrity receipt'):
                verify_geometry_receipt(root, balanced)
            receipt.write_text(json.dumps({'sha256': {name: digest(root/name) for name in names}}))
            self.assertTrue(verify_geometry_receipt(root, balanced))
            self.assertTrue(verify_geometry_receipt(root, fill))
            self.assertTrue(verify_geometry_receipt(root, legacy))
            (root/'comparison-features.pt').write_bytes(b'changed frozen bank')
            with self.assertRaisesRegex(ValueError, 'Frozen input'):
                verify_geometry_receipt(root, balanced)
            with self.assertRaisesRegex(ValueError, 'Frozen input'):
                verify_geometry_receipt(root, fill)

    def test_balanced_training_rejects_missing_receipt_before_model_loading(self):
        from distillation.train import train
        with tempfile.TemporaryDirectory() as temp:
            cfg = Config(output=temp, teacher_source='cached_comparisons', geometry_anchors='balanced')
            with patch('distillation.train.StudentSampler') as student, \
                 patch('distillation.train.PickScoreFeatures') as scorer:
                with self.assertRaisesRegex(ValueError, 'Missing required integrity receipt'):
                    train(cfg, ['training prompt'])
                student.assert_not_called()
                scorer.assert_not_called()
            self.assertFalse((Path(temp)/'train.jsonl').exists())

    def test_generic_checkpoint_compatibility_is_unchanged(self):
        with tempfile.TemporaryDirectory() as temp:
            self.assertFalse(verify_receipt(temp, 'checkpoint-integrity.json'))
            with self.assertRaisesRegex(ValueError, 'Missing required integrity receipt'):
                verify_receipt(temp, 'checkpoint-integrity.json', allow_missing=False)


if __name__ == '__main__':
    unittest.main()
