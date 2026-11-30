import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
from PIL import Image

from distillation.comparisons import data, geometry_matrices, rows
from distillation.experiment import mean_ci, report


class ComparisonPipelineTests(unittest.TestCase):
    def test_unequal_anchor_counts_preserve_equal_source_mass(self):
        g = np.zeros((3, 6, 3))
        g[:2, :2, 0] = 1
        g[:2, 2:, 1] = 2
        g[2, :, 2] = 100  # Held-out gradients cannot affect H or U.
        weights = np.array([.25, .25, .125, .125, .125, .125])
        h, _, _, u, hc, roots = geometry_matrices(g, np.array([True, True, False]), 2, weights)
        np.testing.assert_allclose(h, np.diag([.5, 2., 0.]))
        np.testing.assert_allclose(hc[:2].mean(0), u.T @ h @ u)
        np.testing.assert_allclose(roots @ roots, hc, atol=1e-12)
        np.testing.assert_allclose(hc[2], 0)
        for bad in (weights * 2, np.zeros(6), np.ones(5), np.full(6, np.nan)):
            with self.assertRaises(ValueError):
                geometry_matrices(g, np.array([True, True, False]), 2, bad)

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


if __name__ == '__main__':
    unittest.main()
