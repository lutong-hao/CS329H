import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch
from PIL import Image

from distillation.comparisons import (assemble_anchor_gradients, assemble_balanced_fill_gradients,
    build_geometry, conditional_geometry_diagnostics, data, geometry_matrices, rows, sha,
    source_reward_separation, teacher_sample_count, teacher_sample_counts)
from distillation.config import Config, fingerprint, protocol
from distillation.experiment import mean_ci, report


class ComparisonPipelineTests(unittest.TestCase):
    def test_variable_counts_do_not_change_equal_source_or_prompt_geometry_weight(self):
        # Same source distributions represented by different numbers of anchors.
        teacher = torch.tensor([[[2., 0.]]*2 + [[99., 99.]]*2, [[2., 0.]]*4], dtype=torch.float64)
        original = torch.tensor([[[0., 3.]]*6, [[0., 3.]]*4 + [[99., 99.]]*2], dtype=torch.float64)
        gradients, weights = assemble_balanced_fill_gradients(teacher, original, [2, 4], total=8)
        self.assertEqual(gradients.shape, (2, 8, 2))
        self.assertEqual(weights.dtype, torch.float64)
        for i, count in enumerate((2, 4)):
            self.assertAlmostEqual(float(weights[i, :count].sum()), .5)
            self.assertAlmostEqual(float(weights[i, count:].sum()), .5)
        h, _, _, u, hc, roots = geometry_matrices(gradients, [True, False], rank=2, weights=weights)
        expected = np.diag([2., 4.5])
        np.testing.assert_allclose(h, expected)
        np.testing.assert_allclose(hc, np.stack([u.T@expected@u]*2))
        np.testing.assert_allclose(roots@roots, hc, atol=1e-12)
        diagnostic = conditional_geometry_diagnostics(gradients, u, hc, [True, False], weights)
        np.testing.assert_allclose(diagnostic['per_prompt'][0]['eigenvalues'], [4.5, 2.])
        self.assertEqual(diagnostic['train']['rank_histogram'], {'2': 1})
        with self.assertRaisesRegex(ValueError, 'sum to one'):
            geometry_matrices(gradients, [True, False], rank=2, weights=weights*2)
        with self.assertRaisesRegex(ValueError, 'valid teacher counts'):
            assemble_balanced_fill_gradients(teacher, original, [0, 4], total=8)

    def test_source_score_means_ignore_padding_with_unequal_counts(self):
        result = source_reward_separation([[10., 20., 0., 0.], [20., 20., 20., 20.]],
                                         [[5., 5., 5.], [10., 0., 0.]], [True, True],
                                         teacher_counts=[2, 4], original_counts=[3, 1])
        self.assertEqual(result['train']['teacher_pickscore_mean'], 17.5)
        self.assertEqual(result['train']['original_pickscore_mean'], 7.5)

    def test_source_reward_separation_preserves_split_and_equal_prompt_weight(self):
        teacher = [[9., 11.], [13., 15.], [30., 40.]]
        original = [[8.], [16.], [5.]]
        result = source_reward_separation(teacher, original, [True, True, False])
        self.assertEqual(result['train']['prompts'], 2)
        self.assertEqual(result['train']['teacher_pickscore_mean'], 12.)
        self.assertEqual(result['train']['teacher_minus_original_mean'], 0.)
        self.assertEqual(result['train']['positive_prompt_gap_fraction'], .5)
        self.assertEqual(result['heldout']['teacher_minus_original_mean'], 30.)
        self.assertIsNone(source_reward_separation(teacher, None, [True, True, False]))

    def test_pair_selection_is_disjoint_and_reuses_exact_cache(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            images = root / 'images'
            images.mkdir()
            manifest = root / 'source.jsonl'
            examples = []
            for i in range(200):
                names = []
                for j in range(2):
                    v = 2*i+j
                    name = f'{v}.png'
                    Image.new('RGB', (3, 3), (v % 256, v // 256, (v*37) % 256)).save(images/name)
                    names.append(name)
                examples.append(dict(prompt=f'Unique prompt {i}', images=names,
                                     generators=['stable-diffusion-xl-beta-v2-2-2']*2,
                                     label=i%2, uids=[f'{i}-0', f'{i}-1']))
            # Different caption, same images/UIDs: it must not cross the split boundary.
            examples.insert(1, dict(examples[0], prompt='Duplicate pixels'))
            manifest.write_text(''.join(json.dumps(r)+'\n' for r in examples))
            with contextlib.redirect_stdout(io.StringIO()):
                path = data(root/'run', 64, 8, manifest, images)
                again = data(root/'run', 64, 8, manifest, images)
            self.assertEqual(path, again)
            selected = rows(path)
            self.assertEqual(sum(r['split']=='train' for r in selected), 64)
            self.assertEqual(sum(r['split']=='heldout' for r in selected), 8)
            self.assertEqual(len({r['prompt_key'] for r in selected}), 72)
            self.assertEqual(len({h for r in selected for h in r['decoded_hashes']}), 144)
            self.assertTrue(all(len(r['images'])==2 for r in selected))
            changed = json.loads((path.parent/'selection.json').read_text())
            self.assertIn('stable-diffusion-xl-beta-v2-2-2', changed['generator_counts'])
            # Existing labeled caches created before unlabeled support still resume.
            changed['request'].pop('allow_unlabeled')
            (path.parent/'selection.json').write_text(json.dumps(changed))
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(data(root/'run', 64, 8, manifest, images), path)
            with self.assertRaises(ValueError):
                data(root/'run', 65, 8, manifest, images)

    def test_heldout_directions_do_not_leak_into_rank64_geometry(self):
        g = np.zeros((72, 2, 160))
        g[:64] = np.eye(160)[:128].reshape(64, 2, 160)
        g[64:, :, 159] = 100
        mask = np.arange(72) < 64
        h, ev, _, u, hc, roots = geometry_matrices(g, mask, rank=64)
        expected = np.diag([1/128]*128 + [0]*32)
        np.testing.assert_allclose(h, expected)
        np.testing.assert_allclose(u.T@u, np.eye(64), atol=1e-12)
        np.testing.assert_allclose(g[~mask]@u, 0, atol=1e-12)
        np.testing.assert_allclose(roots@roots, hc, atol=1e-12)
        self.assertEqual(u.shape, (160, 64))
        self.assertAlmostEqual(ev[:64].sum()/ev.sum(), .5)
        with self.assertRaises(ValueError):
            geometry_matrices(np.ones((72,2,160)), mask, rank=64)

    def test_balanced_geometry_averages_sources_and_excludes_extra_teacher_targets(self):
        teacher = torch.arange(4*6*12, dtype=torch.float64).reshape(4, 6, 12) / 100
        original = torch.eye(12, dtype=torch.float64)[:8].reshape(4, 2, 12)
        anchors = assemble_anchor_gradients(teacher, original, 2)
        self.assertEqual(anchors.shape, (4, 4, 12))
        torch.testing.assert_close(anchors[:, :2], teacher[:, :2])
        torch.testing.assert_close(anchors[:, 2:], original)
        mask = np.array([True, True, True, False])
        h, _, _, u, hc, roots = geometry_matrices(anchors, mask, rank=4)
        flat = anchors.numpy()[mask].reshape(-1, 12)
        np.testing.assert_allclose(h, flat.T @ flat / len(flat))
        projected = anchors.numpy() @ u
        np.testing.assert_allclose(hc, np.einsum('nlk,nlj->nkj', projected, projected) / 4)
        np.testing.assert_allclose(roots @ roots, hc, atol=1e-12)
        changed = teacher.clone()
        changed[:, 2:] = 1e5
        torch.testing.assert_close(assemble_anchor_gradients(changed, original, 2), anchors)
        with self.assertRaisesRegex(ValueError, 'distinct teacher'):
            assemble_anchor_gradients(teacher, original, 7)
        with self.assertRaisesRegex(ValueError, 'same finite original'):
            assemble_anchor_gradients(teacher, original[:, :1], 2)

    def test_eight_anchors_expand_conditional_rank_without_changing_estimator(self):
        g = np.tile(np.eye(8)[None], (3, 1, 1))
        mask = np.array([True, True, False])
        _, _, _, u, hc, roots = geometry_matrices(g, mask, rank=8)
        np.testing.assert_allclose(hc, np.tile((np.eye(8) / 8)[None], (3, 1, 1)))
        np.testing.assert_allclose(roots @ roots, hc, atol=1e-14)
        report = conditional_geometry_diagnostics(g, u, hc, mask)
        self.assertEqual(report['rank_upper_bound'], 8)
        self.assertEqual(report['train']['rank_histogram'], {'8': 2})
        self.assertAlmostEqual(report['train']['effective_rank_median'], 8.)
        two = g[:, :2]
        hc_two = np.tile((np.diag([.5, .5] + [0.] * 6))[None], (3, 1, 1))
        report_two = conditional_geometry_diagnostics(two, u, hc_two, mask)
        self.assertEqual(report_two['train']['rank_histogram'], {'2': 2})
        self.assertAlmostEqual(report_two['train']['effective_rank_median'], 2.)

    def test_invalid_geometry_masks_and_nonfinite_anchors_fail(self):
        for mask in ([0, 1], [False, False], [True]):
            with self.subTest(mask=mask), self.assertRaises(ValueError):
                geometry_matrices(np.ones((2, 4, 3)), mask, rank=1)
        with self.assertRaises(ValueError):
            geometry_matrices(np.full((2, 4, 3), np.nan), [True, False], rank=1)

    def test_prompt_bootstrap_records_paired_gain(self):
        result = mean_ci([2.5]*8)
        self.assertEqual(result['mean'], 2.5)
        self.assertEqual(result['ci95'], [2.5, 2.5])

    def test_final_report_records_completed_training_and_heldout_statistics(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            geometry = dict(rank=64, eigenvalues=[1.0]*128, train_comparisons=64,
                            heldout_comparisons=8, retained_energy=.5, heldout_retained_energy=.25)
            evaluation = {'metrics': {'pickscore_gain': {'mean': .2, 'ci95': [.1, .3]}}}
            training = [dict(step=i, loss=1/i, transport=.5/i, preservation=.5/i,
                             pickscore_gain=.1*i, peak_cuda_gib=8., step_seconds=2.) for i in (1, 2)]
            (root/'geometry-report.json').write_text(json.dumps(geometry))
            (root/'evaluation-report.json').write_text(json.dumps(evaluation))
            (root/'train.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in training))
            report(root)
            summary = json.loads((root/'summary.json').read_text())
            self.assertEqual(summary['optimizer_updates'], 2)
            self.assertEqual(summary['recorded_update_seconds'], 4.)
            self.assertEqual(summary['evaluation'], evaluation)
            for name in ('training.csv', 'summary.md', 'metrics.png', 'metrics.pdf'):
                self.assertGreater((root/name).stat().st_size, 0)


class ToyFeatures:
    device = torch.device('cpu')

    def __init__(self, cfg):
        pass

    def encode_images(self, pixels):
        return pixels.mean(dim=(-2, -1))

    def encode_text(self, prompts):
        return torch.ones(len(prompts), 3)

    def score(self, features, text):
        return features.square().sum(-1)

    def gradients(self, features, text):
        return 2 * features


class ToyOriginalSampler:
    calls = 0

    def __init__(self, cfg, trainable=False):
        if trainable:
            raise AssertionError('Geometry anchors must use the unadapted student')
        self.resolution = cfg.student_resolution

    def conditioning(self, prompt):
        return prompt

    def noise(self, seed):
        return torch.rand((1, 3, 1, 1), generator=torch.Generator().manual_seed(seed))

    def sample(self, noise, conditioning):
        type(self).calls += 1
        return noise.expand(1, 3, self.resolution, self.resolution).clone()


class GeometryCacheIntegrationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        source = self.root / 'source'
        source.mkdir()
        examples = []
        for i in range(4):
            names = []
            for j in range(4):
                v = i*4+j+1
                name = f'{v}.png'
                Image.new('RGB', (4, 4), (v*7, v*v % 256, v*37 % 256)).save(source/name)
                names.append(name)
            examples.append(dict(prompt=f'Prompt {i}', images=names,
                generators=['stable-diffusion-xl-base-1.0']*4, label=None,
                split='train' if i < 2 else 'heldout'))
        manifest = source / 'manifest.jsonl'
        manifest.write_text(''.join(json.dumps(r)+'\n' for r in examples))
        selected = data(self.root / 'run', 2, 2, manifest, source, allow_unlabeled=True)
        self.cfg = Config(output=str(self.root / 'run'), teacher_source='cached_comparisons',
                          teacher_samples=4, teacher_batch=2, anchors_per_source=2,
                          student_resolution=64, rank=3, precision='fp32',
                          comparison_manifest_sha256=sha(selected))
        self.cfg.geometry_anchors = 'balanced'
        ToyOriginalSampler.calls = 0

    def build(self):
        with patch('distillation.models.PickScoreFeatures', ToyFeatures), \
             patch('distillation.models.StudentSampler', ToyOriginalSampler), \
             contextlib.redirect_stdout(io.StringIO()):
            build_geometry(self.cfg)

    def test_balanced_build_freezes_separate_banks_and_reuses_exact_original_tensors(self):
        self.build()
        root = Path(self.cfg.output)
        bank = torch.load(root/'geometry.pt', weights_only=True)
        features = torch.load(root/'comparison-features.pt', weights_only=True)
        mask = features['train_mask']
        self.assertEqual(ToyOriginalSampler.calls, 8)
        self.assertEqual(bank['teacher_features'].shape, (2, 4, 3))
        self.assertEqual(bank['original_anchor_features'].shape, (2, 2, 3))
        torch.testing.assert_close(bank['teacher_features'], features['features'][mask])
        torch.testing.assert_close(bank['gradients'], features['anchor_gradients'][mask])
        torch.testing.assert_close(bank['gradients'][:, :2], features['gradients'][mask, :2])
        self.assertFalse(torch.equal(bank['gradients'], features['gradients'][mask]))
        receipts = json.loads((root/'geometry-integrity.json').read_text())
        self.assertEqual(receipts['protocol_hash'], bank['protocol_hash'])
        for name, checksum in receipts['sha256'].items():
            self.assertEqual(sha(root/name), checksum)
        image_files = sorted((root/'geometry-anchors/original').rglob('*.pt'))
        before = {p: p.read_bytes() for p in image_files}
        self.build()
        self.assertEqual(ToyOriginalSampler.calls, 8)
        self.assertEqual({p: p.read_bytes() for p in image_files}, before)
        again = torch.load(root/'geometry.pt', weights_only=True)
        for name in ('H', 'U', 'Hc', 'root', 'teacher_features', 'gradients'):
            torch.testing.assert_close(again[name], bank[name], rtol=0, atol=0)

    def variable_setup(self):
        source = self.root/'source'
        manifest = source/'manifest.jsonl'
        examples = rows(manifest)
        for i, row in enumerate(examples):
            count = 2 if i % 2 == 0 else 4
            row['images'] = row['images'][:count]
            row['generators'] = row['generators'][:count]
        manifest.write_text(''.join(json.dumps(r)+'\n' for r in examples))
        run = self.root/'variable'
        selected = data(run, 2, 2, manifest, source, allow_unlabeled=True,
                        teacher_samples=4, variable_teacher_samples=True, min_teacher_samples=2)
        self.assertEqual(data(run, 2, 2, manifest, source, allow_unlabeled=True,
                             teacher_samples=4, variable_teacher_samples=True, min_teacher_samples=2), selected)
        self.assertEqual(sorted(teacher_sample_counts(selected)), [2, 2, 4, 4])
        with self.assertRaisesRegex(ValueError, 'same nonzero'):
            teacher_sample_count(selected)
        self.cfg.output = str(run)
        self.cfg.geometry_anchors = 'balanced_fill'
        self.cfg.variable_teacher_samples = True
        self.cfg.min_teacher_samples = 2
        self.cfg.geometry_anchor_total = 8
        self.cfg.comparison_manifest_sha256 = sha(selected)
        return source, examples, selected

    def test_variable_import_links_images_and_compact_geometry_excludes_padding(self):
        source, examples, selected = self.variable_setup()
        originals = {row['prompt']: row for row in examples}
        for row in rows(selected):
            for original, saved in zip(originals[row['prompt']]['images'], row['images']):
                self.assertEqual((source/original).stat().st_ino, (selected.parent/saved).stat().st_ino)
        self.build()
        root = Path(self.cfg.output)
        bank = torch.load(root/'geometry.pt', weights_only=True)
        features = torch.load(root/'comparison-features.pt', weights_only=True)
        mask = features['train_mask']
        self.assertEqual(ToyOriginalSampler.calls, 20)
        self.assertEqual(features['features'].shape, (4, 4, 3))
        self.assertEqual(features['anchor_gradients'].shape, (4, 8, 3))
        self.assertEqual(bank['gradients'].shape, (2, 8, 3))
        self.assertEqual(features['original_anchor_features'].shape, (4, 6, 3))
        for i, count in enumerate(features['teacher_counts'].tolist()):
            self.assertTrue(torch.all(features['features'][i, count:] == 0))
            self.assertEqual(int(features['teacher_mask'][i].sum()), count)
            self.assertEqual(int(features['original_counts'][i]), 8-count)
            self.assertAlmostEqual(float(features['anchor_weights'][i, :count].sum()), .5)
            self.assertAlmostEqual(float(features['anchor_weights'][i, count:].sum()), .5)
        expected = np.einsum('na,nad,nae->de', features['anchor_weights'][mask].numpy(),
                             features['anchor_gradients'][mask].numpy(), features['anchor_gradients'][mask].numpy()) / 2
        np.testing.assert_allclose(bank['H'], expected, atol=1e-7)
        self.assertEqual(features['anchor_source_counts_sha256'], fingerprint(features['anchor_source_counts'].tolist()))
        self.assertFalse((root/'geometry-anchors/original').exists())
        compact = sorted((root/'geometry-anchors/original-compact').glob('*.pt'))
        self.assertEqual(len(compact), 4)
        for path in compact:
            cached = torch.load(path, weights_only=True)
            self.assertNotIn('image', cached)
            self.assertEqual(len(cached['generated_image_sha256']), cached['identity']['samples'])
        before = [p.read_bytes() for p in compact]
        self.build()
        self.assertEqual(ToyOriginalSampler.calls, 20)
        self.assertEqual(before, [p.read_bytes() for p in compact])

    def test_compact_original_anchor_tampering_fails_before_reuse(self):
        self.variable_setup()
        self.build()
        path = next((Path(self.cfg.output)/'geometry-anchors/original-compact').glob('*.pt'))
        original = torch.load(path, weights_only=True)
        for field in ('features', 'identity'):
            modified = dict(original)
            if field == 'features':
                modified[field] = original[field]*0
            else:
                modified[field] = {**original[field], 'samples': -1}
            torch.save(modified, path)
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, 'changed'):
                self.build()

    def test_original_anchor_checksum_or_identity_changes_fail_closed(self):
        self.build()
        path = next((Path(self.cfg.output)/'geometry-anchors/original').rglob('*.pt'))
        original = torch.load(path, weights_only=True)
        for field in ('image', 'identity'):
            modified = dict(original)
            if field == 'image':
                modified['image'] = original['image'] * 0
            else:
                modified['identity'] = {**original['identity'], 'seed': -1}
            torch.save(modified, path)
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, 'changed'):
                self.build()
        torch.save(original, path)

    def test_teacher_only_keeps_legacy_bank_shapes_and_generates_no_original_images(self):
        self.cfg.geometry_anchors = 'teacher_only'
        self.build()
        root = Path(self.cfg.output)
        bank = torch.load(root/'geometry.pt', weights_only=True)
        features = torch.load(root/'comparison-features.pt', weights_only=True)
        self.assertEqual(ToyOriginalSampler.calls, 0)
        self.assertNotIn('original_anchor_features', bank)
        self.assertNotIn('anchor_gradients', features)
        torch.testing.assert_close(bank['gradients'], features['gradients'][features['train_mask']])
        self.assertEqual(bank['protocol']['version'], 1)

    def test_optional_teacher_resolution_uses_shared_pixels_and_records_new_protocol(self):
        from distillation.image_preprocessing import image_tensor
        self.cfg.teacher_image_policy = 'student_resolution'
        self.cfg.student_resolution = 256
        observed_shapes = []
        encode_images = ToyFeatures.encode_images
        def record_shape(model, pixels):
            observed_shapes.append(tuple(pixels.shape[-2:]))
            return encode_images(model, pixels)
        with patch('distillation.image_preprocessing.image_tensor', wraps=image_tensor) as loader, \
             patch.object(ToyFeatures, 'encode_images', record_shape):
            self.build()
        self.assertEqual(loader.call_count, 16)
        for call in loader.call_args_list:
            self.assertEqual(call.args[1], self.cfg.student_resolution)
        self.assertEqual(set(observed_shapes), {(256, 256)})
        root = Path(self.cfg.output)
        bank = torch.load(root/'geometry.pt', weights_only=True)
        self.assertEqual(bank['protocol']['version'], 5)
        report = json.loads((root/'geometry-report.json').read_text())
        self.assertEqual(report['teacher_image_policy'], 'student_resolution')
        self.assertEqual(report['teacher_input_resolution'], 256)
        self.cfg.teacher_image_policy = 'native'
        with self.assertRaisesRegex(ValueError, 'Cache protocol changed'):
            self.build()


if __name__ == '__main__':
    unittest.main()
