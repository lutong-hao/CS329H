"""Reproduce Figure 3 bootstrap summaries from saved per-image VM responses."""
from pathlib import Path
import json
import numpy as np

DATA = Path(__file__).resolve().parents[1] / 'evidence/nonlinear'
raw = np.load(DATA / 'observed_responses.npz')
saved = np.load(DATA / 'plotted_statistics.npz')
ids = raw['prompt_ids']
groups, counts = np.unique(ids, return_counts=True)
assert len(groups) == 64 and np.all(counts == 2)
np.testing.assert_array_equal(raw['alpha'], saved['alpha'])
np.testing.assert_array_equal(raw['concepts'], saved['concepts'])
np.testing.assert_allclose(raw['reward'][..., 50], 0, atol=1e-12)
rng = np.random.default_rng(3292026)
w = rng.multinomial(64, np.ones(64) / 64, size=2500) / 64
sw = rng.multinomial(20, np.ones(20) / 20, size=2500) / 20
prompt = np.stack([raw['reward'][:, ids == g].mean(1) for g in groups], axis=1)
means, widths = [], []
for method in range(4):
    draws = np.zeros((2500, 3, 101))
    if method < 3:
        draws = (w @ prompt[method].reshape(64, -1)).reshape(2500, 3, 101)
    else:
        for seed in range(20):
            draws += sw[:, seed, None, None] * (
                w @ prompt[seed + 3].reshape(64, -1)).reshape(2500, 3, 101)
    means.append(draws.mean(0))
    widths.append(1.96 * draws.std(0, ddof=1))
np.testing.assert_allclose(means, saved['curve_mean'], atol=1e-12, rtol=0)
np.testing.assert_allclose(widths, saved['curve_halfwidth'], atol=1e-12, rtol=0)
print(json.dumps({'verified_points': 1212, 'anchors': len(ids),
                  'prompts': len(groups), 'bootstrap_draws': 2500,
                  'maximum_mean_error': float(np.max(np.abs(means - saved['curve_mean'])))}, indent=2))
