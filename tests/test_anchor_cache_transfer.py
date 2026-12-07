import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch

from distillation.anchor_cache_transfer import _identity, transfer_anchor_cache
from distillation.comparisons import _compact_original_anchor_features, _tensor_checksum, sha
from distillation.config import Config, fingerprint, protocol


class AnchorCacheTransferTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.source, self.destination = self.root / 'source', self.root / 'subset'
        self.records = [dict(prompt=f'prompt {i}', split='train' if i < 3 else 'heldout',
            images=[f'images/{i}-{j}.jpg' for j in range(2)],
            uids=[f'uid-{i}-{j}' for j in range(2)],
            generators=['stable-diffusion-xl-1.0'] * 2,
            image_sha256=[fingerprint([i, j]) for j in range(2)]) for i in range(4)]
        self.old_cfg, self.old_spec = self.prepare(self.source, self.records, 625)
        self.new_cfg, self.new_spec = self.prepare(self.destination, self.records[:2] + self.records[3:], 250)
        self.mapping = {0: 0, 1: 1, 3: 2}
        (self.source / 'protocol.json').write_text(json.dumps(self.old_spec))
        for i in range(4):
            self.save_cache(i)

    def prepare(self, root, records, updates):
        (root / 'data').mkdir(parents=True)
        manifest = root / 'data/comparisons.jsonl'
        manifest.write_text(''.join(json.dumps(row) + '\n' for row in records))
        cfg = Config(output=str(root), prompts=str(root / 'train-prompts.jsonl'),
            teacher_source='cached_comparisons', teacher_model='cached SDXL-family image sets',
            teacher_revision=sha(manifest), comparison_manifest_sha256=sha(manifest),
            teacher_samples=2, anchors_per_source=2, teacher_batch=2,
            geometry_anchors='balanced_fill', variable_teacher_samples=True,
            geometry_anchor_total=6, updates=updates, accumulation_steps=8, precision='fp32', strict_numerics=True,
            student_resolution=256, teacher_image_policy='student_resolution')
        (root / 'resolved-config.json').write_text(json.dumps(cfg.to_dict()))
        spec = protocol(cfg, [row['prompt'] for row in records if row['split'] == 'train'])
        return cfg, spec

    def source_path(self, index):
        return self.source / f'geometry-anchors/original-compact/{index:06d}.pt'

    def destination_path(self, index):
        return self.destination / f'geometry-anchors/original-compact/{index:06d}.pt'

    def save_cache(self, index):
        tensors = dict(features=torch.arange(12, dtype=torch.float32).reshape(4, 3) + index,
                       scores=torch.arange(4, dtype=torch.float32),
                       gradients=torch.ones(4, 3, dtype=torch.float32))
        hashes = [fingerprint([index, j, 'image']) for j in range(4)]
        value = dict(identity=_identity(self.old_cfg, self.old_spec, self.records, [4] * 4, index),
            **tensors, tensor_sha256={name: _tensor_checksum(tensor) for name, tensor in tensors.items()},
            generated_image_sha256=hashes, generated_image_sha256_digest=fingerprint(hashes))
        path = self.source_path(index)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(value, path)

    def transfer(self):
        return transfer_anchor_cache(self.source, self.destination, self.mapping)

    def test_reuse_preserves_tensors_and_source_but_rebinds_identity(self):
        before = {i: self.source_path(i).read_bytes() for i in range(4)}
        report = self.transfer()
        self.assertEqual(report['reused_prompts'], 2)
        self.assertEqual(report['reused_samples'], 8)
        self.assertEqual(report['changed_seed_prompts'], 1)
        self.assertEqual(report['missing_prompts'], 0)
        self.assertFalse(self.destination_path(2).exists())
        for i in range(2):
            old = torch.load(self.source_path(i), weights_only=True)
            new = torch.load(self.destination_path(i), weights_only=True)
            self.assertNotEqual(old['identity']['protocol_hash'], new['identity']['protocol_hash'])
            self.assertNotEqual(old['identity']['source_counts_sha256'], new['identity']['source_counts_sha256'])
            self.assertEqual(old['identity']['seeds'], new['identity']['seeds'])
            for name in ('features', 'scores', 'gradients'):
                torch.testing.assert_close(old[name], new[name], rtol=0, atol=0)
            self.assertEqual(new['cache_transfer']['source_cache_sha256'], sha(self.source_path(i)))
        self.assertEqual(before, {i: self.source_path(i).read_bytes() for i in range(4)})
        self.assertFalse((self.destination / 'geometry.complete').exists())
        self.assertFalse((self.destination / 'geometry.pt').exists())
        self.assertFalse((self.destination / 'protocol.json').exists())

    def test_idempotent_and_recover_after_receipt_write_interruption(self):
        first = self.transfer()
        snapshots = {i: self.destination_path(i).read_bytes() for i in range(2)}
        (self.destination / 'anchor-cache-transfer.json').unlink()
        self.assertEqual(first, self.transfer())
        self.assertEqual(first, self.transfer())
        self.assertEqual(snapshots, {i: self.destination_path(i).read_bytes() for i in range(2)})

    def test_missing_cache_and_partial_temporary_file_are_skipped(self):
        self.source_path(1).unlink()
        self.source_path(1).with_suffix('.pt.tmp').write_bytes(b'unfinished')
        report = self.transfer()
        self.assertEqual(report['reused_prompts'], 1)
        self.assertEqual(report['missing_prompts'], 1)
        self.assertEqual(report['changed_seed_prompts'], 1)
        self.save_cache(1)
        self.assertEqual(self.transfer()['reused_prompts'], 2)

    def test_corrupted_completed_cache_is_never_silently_skipped(self):
        path = self.source_path(0)
        original = path.read_bytes()
        for kind in ('unreadable', 'identity', 'tensor', 'nonfinite', 'shape', 'image_digest'):
            with self.subTest(kind=kind):
                path.write_bytes(original)
                value = torch.load(path, weights_only=True)
                if kind == 'unreadable':
                    path.write_bytes(b'incomplete completed file')
                else:
                    if kind == 'identity':
                        value['identity']['seeds'][0] += 1
                    elif kind == 'tensor':
                        value['features'][0, 0] += 1
                    elif kind == 'nonfinite':
                        value['features'][0, 0] = float('nan')
                        value['tensor_sha256']['features'] = _tensor_checksum(value['features'])
                    elif kind == 'shape':
                        value['scores'] = value['scores'].reshape(4, 1)
                        value['tensor_sha256']['scores'] = _tensor_checksum(value['scores'])
                    else:
                        value['generated_image_sha256_digest'] = '0' * 64
                    torch.save(value, path)
                with self.assertRaises(ValueError):
                    self.transfer()
                self.assertFalse(self.destination_path(0).exists())

    def test_policy_change_fails_closed(self):
        config_path = self.destination / 'resolved-config.json'
        original = json.loads(config_path.read_text())
        for field, value in dict(precision='fp16', student_steps=31, student_revision='changed',
                                 strict_numerics=False, activation_checkpointing=False,
                                 student_resolution=512, gradient_steps=7).items():
            with self.subTest(field=field):
                config_path.write_text(json.dumps(dict(original, **{field: value})))
                with self.assertRaisesRegex(ValueError, 'policy differs'):
                    self.transfer()
        config_path.write_text(json.dumps(original))

    def test_prompt_mapping_validation_and_completed_geometry_guard(self):
        for mapping in ({0: 0, 1: 1}, {0: 0, 1: 0, 3: 2}, {1: 0, 0: 1, 3: 2}, {0: 0, 1: 1, 9: 2}):
            with self.subTest(mapping=mapping), self.assertRaises(ValueError):
                transfer_anchor_cache(self.source, self.destination, mapping)
        (self.destination / 'geometry.complete').touch()
        with self.assertRaisesRegex(ValueError, 'geometry already exists'):
            self.transfer()

    def test_tampered_destination_does_not_get_overwritten(self):
        self.transfer()
        path = self.destination_path(0)
        value = torch.load(path, weights_only=True)
        value['features'] += 1
        value['tensor_sha256']['features'] = _tensor_checksum(value['features'])
        torch.save(value, path)
        before = path.read_bytes()
        with self.assertRaisesRegex(ValueError, 'differs from this migration'):
            self.transfer()
        self.assertEqual(path.read_bytes(), before)

    def test_protocol_manifest_and_receipt_tampering_fail(self):
        (self.source / 'protocol.json').write_text('{}')
        with self.assertRaisesRegex(ValueError, 'protocol changed'):
            self.transfer()
        (self.source / 'protocol.json').write_text(json.dumps(self.old_spec))
        self.transfer()
        report = self.destination / 'anchor-cache-transfer.json'
        report.write_text('{}')
        with self.assertRaisesRegex(ValueError, 'different subset'):
            self.transfer()

    def test_geometry_builder_accepts_copies_and_only_generates_missing_dev_anchors(self):
        # A smaller prompt batch changes optimization, not cached generation.
        self.new_cfg.accumulation_steps = 4
        (self.destination / 'resolved-config.json').write_text(json.dumps(self.new_cfg.to_dict()))
        self.assertEqual(protocol(self.new_cfg, [row['prompt'] for row in self.records[:2]]), self.new_spec)
        self.transfer()

        class Sampler:
            calls = 0

            def __init__(self, cfg, trainable):
                self.cfg = cfg

            def conditioning(self, prompt):
                return prompt

            def noise(self, seed):
                return seed

            def sample(self, noise, conditioning):
                Sampler.calls += 1
                return torch.full((1, 3, 256, 256), 0.5)

        class Features:
            device = 'cpu'

            def encode_images(self, image):
                return image.mean(dim=(2, 3))

            def encode_text(self, prompts):
                return torch.ones(len(prompts), 3)

            def score(self, features, text):
                return (features * text).sum(dim=1)

            def gradients(self, features, text):
                return text.clone()

        records = self.records[:2] + self.records[3:]
        with patch('distillation.models.StudentSampler', Sampler), contextlib.redirect_stdout(io.StringIO()):
            result = _compact_original_anchor_features(self.new_cfg, records, Features(), self.new_spec, [4] * 3)
        self.assertEqual(Sampler.calls, 4)
        self.assertEqual(result[0].shape, (3, 4, 3))
        self.assertTrue(self.destination_path(2).is_file())
        reused = torch.load(self.destination_path(0), weights_only=True)
        self.assertIn('cache_transfer', reused)

        from PIL import Image
        self.new_cfg.save_original_anchor_pngs = True
        self.new_cfg.output = str(self.root / 'with-images')
        records = records[:1]
        with patch('distillation.models.StudentSampler', Sampler), contextlib.redirect_stdout(io.StringIO()):
            _compact_original_anchor_features(self.new_cfg, records, Features(), self.new_spec, [4])
            calls = Sampler.calls
            _compact_original_anchor_features(self.new_cfg, records, Features(), self.new_spec, [4])
            self.assertEqual(Sampler.calls, calls)
            png = Path(self.new_cfg.output) / 'geometry-anchors/original-png/000000/0000.png'
            with Image.open(png) as saved:
                self.assertEqual(saved.size, (self.new_cfg.student_resolution,) * 2)
                self.assertEqual(saved.mode, 'RGB')
            png.write_bytes(b'corrupt')
            with self.assertRaisesRegex(ValueError, 'PNG cache differs'):
                _compact_original_anchor_features(self.new_cfg, records, Features(), self.new_spec, [4])


if __name__ == '__main__':
    unittest.main()
