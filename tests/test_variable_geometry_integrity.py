"""Fail closed on mismatched ragged geometry counts, weights and cache padding."""
import copy
import json
from pathlib import Path
import tempfile
import unittest

import torch

from cluster.fork_training import validate_tensor_banks
from distillation.comparisons import assemble_balanced_fill_gradients
from distillation.config import Config, fingerprint, protocol


class VariableGeometryIntegrityTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.cfg = Config(teacher_source='cached_comparisons', geometry_anchors='balanced_fill',
            variable_teacher_samples=True, teacher_samples=4, teacher_batch=4, anchors_per_source=2,
            min_teacher_samples=2, geometry_anchor_total=8, rank=3)
        counts = torch.tensor([2, 4, 3])
        mask = torch.tensor([True, True, False])
        teacher_mask = torch.arange(4)[None] < counts[:, None]
        original_counts = 8-counts
        original_mask = torch.arange(6)[None] < original_counts[:, None]
        source_counts = torch.stack((counts, original_counts), dim=1)
        teacher = torch.arange(36, dtype=torch.float32).reshape(3, 4, 3) * teacher_mask[..., None]
        original = torch.arange(54, dtype=torch.float32).reshape(3, 6, 3) * original_mask[..., None]
        gradients, weights = assemble_balanced_fill_gradients(teacher, original, counts, total=8)
        spec = protocol(self.cfg, ['a', 'b'])
        self.bundle = dict(config=self.cfg, protocol=spec, comparisons=[
            dict(prompt=p, images=[f'{p}-{j}' for j in range(int(n))], split='train' if fit else 'heldout')
            for p, n, fit in zip(('a', 'b', 'c'), counts, mask)])
        self.bank = dict(features=teacher, gradients=teacher, scores=teacher[..., 0],
            roots=torch.eye(3).repeat(3, 1, 1), train_mask=mask, teacher_counts=counts,
            teacher_mask=teacher_mask, original_counts=original_counts, original_mask=original_mask,
            anchor_source_counts=source_counts, anchor_source_counts_sha256=fingerprint(source_counts.tolist()),
            original_anchor_features=original, original_scores=original[..., 0],
            anchor_gradients=gradients, anchor_weights=weights, protocol_hash=fingerprint(spec))
        self.geometry = dict(protocol=spec, protocol_hash=fingerprint(spec), U=torch.eye(3),
            teacher_features=teacher[mask], teacher_scores=self.bank['scores'][mask],
            root=self.bank['roots'][mask], gradients=gradients[mask], teacher_counts=counts[mask],
            teacher_mask=teacher_mask[mask], original_counts=original_counts[mask], original_mask=original_mask[mask],
            anchor_source_counts=source_counts[mask],
            anchor_source_counts_sha256=fingerprint(source_counts[mask].tolist()),
            original_anchor_features=original[mask], original_scores=self.bank['original_scores'][mask],
            anchor_weights=weights[mask])

    def validate(self, bank=None, geometry=None):
        torch.save(self.bank if bank is None else bank, self.root/'comparison-features.pt')
        torch.save(self.geometry if geometry is None else geometry, self.root/'geometry.pt')
        validate_tensor_banks(self.root, self.bundle)

    def test_correct_ragged_geometry_passes(self):
        self.validate()

    def test_missing_required_tensor_fields_raise_clear_validation_errors(self):
        fields = ('teacher_counts', 'teacher_mask', 'original_counts', 'original_mask',
                  'anchor_source_counts', 'original_anchor_features', 'original_scores', 'anchor_weights')
        for target in ('bank', 'geometry'):
            for key in fields:
                bank, geometry = copy.deepcopy(self.bank), copy.deepcopy(self.geometry)
                (bank if target == 'bank' else geometry)[key] = None
                with self.subTest(target=target, field=key), self.assertRaises(ValueError):
                    self.validate(bank, geometry)

    def test_source_hashes_counts_and_masks_are_bound_to_manifest(self):
        for target in ('bank', 'geometry'):
            for key in ('anchor_source_counts_sha256', 'anchor_source_counts', 'original_counts',
                        'original_mask', 'teacher_mask'):
                bank, geometry = copy.deepcopy(self.bank), copy.deepcopy(self.geometry)
                values = bank if target == 'bank' else geometry
                if key.endswith('sha256'):
                    values[key] = '0'*64
                elif values[key].dtype == torch.bool:
                    values[key][0, 0] = ~values[key][0, 0]
                else:
                    values[key][0] += 1
                with self.subTest(target=target, field=key), self.assertRaises(ValueError):
                    self.validate(bank, geometry)

    def test_nonfinite_weights_and_nonzero_padding_fail(self):
        bank = copy.deepcopy(self.bank)
        bank['anchor_weights'][0, 0] = float('nan')
        with self.assertRaisesRegex(ValueError, 'finite source-balanced'):
            self.validate(bank)
        for key, location in (('features', (0, 3, 0)), ('original_anchor_features', (1, 5, 0)),
                              ('original_scores', (1, 5))):
            bank = copy.deepcopy(self.bank)
            bank[key][location] = 100
            with self.subTest(field=key), self.assertRaisesRegex(ValueError, 'padding'):
                self.validate(bank)

    def test_packed_teacher_gradients_must_match_teacher_bank(self):
        bank, geometry = copy.deepcopy(self.bank), copy.deepcopy(self.geometry)
        bank['anchor_gradients'][0, 0, 0] += 1
        geometry['gradients'][0, 0, 0] += 1
        with self.assertRaisesRegex(ValueError, 'Packed geometry anchors'):
            self.validate(bank, geometry)

    def test_config_rejects_variable_banks_with_incompatible_geometry_early(self):
        path = self.root/'config.json'
        for mode in ('teacher_only', 'balanced'):
            path.write_text(json.dumps({**self.cfg.to_dict(), 'geometry_anchors': mode}))
            with self.subTest(mode=mode), self.assertRaisesRegex(ValueError, 'require balanced_fill'):
                Config.load(path)
        path.write_text(json.dumps(self.cfg.to_dict()))
        self.assertEqual(Config.load(path), self.cfg)
        path.write_text(json.dumps(Config().to_dict()))
        self.assertFalse(Config.load(path).variable_teacher_samples)


if __name__ == '__main__':
    unittest.main()
