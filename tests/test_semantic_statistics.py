import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'preference'))
from semantic_statistics import (family_stability, grouped, local_probe_projections,
    predictive_comparison, ridge_predict, unit, weighted_correlation)


class SemanticStatisticsTests(unittest.TestCase):
    def test_prompt_balancing(self):
        values = np.array([[1., 2.], [1., 2.], [5., 6.]])
        np.testing.assert_allclose(grouped(values, ['a', 'a', 'b']).mean(0), [3., 4.])

    def test_known_correlations_and_duplicate_prompt(self):
        x = np.array([[1., 3.], [2., 2.], [3., 1.]])
        y = np.array([2., 4., 6.])
        corr, _ = weighted_correlation(x, y, ['a', 'b', 'c'], draws=20)
        np.testing.assert_allclose(corr, [1., -1.])
        repeated, _ = weighted_correlation(x[[0, 0, 1, 2]], y[[0, 0, 1, 2]], ['a', 'a', 'b', 'c'], draws=20)
        np.testing.assert_allclose(repeated, corr)

    def test_ridge_does_not_fit_heldout_targets(self):
        rng = np.random.default_rng(3)
        x = rng.normal(size=(50, 3)); y = x@np.array([1., 2., 3.])
        train = np.arange(50) < 35; ids = np.arange(50)
        p1, c1 = ridge_predict(x, y, train, ids)
        y[~train] = 1e6
        p2, c2 = ridge_predict(x, y, train, ids)
        np.testing.assert_array_equal(p1, p2); np.testing.assert_array_equal(c1, c2)

    def test_semantic_regression_improves_known_heldout_signal(self):
        rng = np.random.default_rng(2)
        x = rng.normal(size=(200, 3)); native = rng.normal(size=200)
        y = 2*x[:, 0]+native
        result = predictive_comparison(x, rng.normal(size=x.shape), native, y,
                                       np.arange(200) < 140, np.arange(200))
        self.assertGreater(result['concept_gain_over_native'], .5)
        self.assertGreater(result['heldout_r2']['native_plus_concepts'], .98)

    def test_family_holdout(self):
        positive = np.array([[[1., 0.]]*6]); negative = -positive
        axes, stability = family_stability(positive, negative, [['a','a','b','b','c','c']])
        np.testing.assert_allclose(axes, [[1., 0.]])
        self.assertAlmostEqual(stability[0]['minimum'], 1.)

    def test_local_probe_matches_linear_chain_rule(self):
        import torch
        v = torch.tensor([[.5, 2., -1.]], dtype=torch.float64, requires_grad=True)
        w = torch.tensor([[1., 2., 0.], [0., 1., 3.]], dtype=torch.float64)
        axes = torch.eye(2, dtype=torch.float64)
        gradients = torch.tensor([[2., -1., 3.]], dtype=torch.float64)
        projections, norms = local_probe_projections(lambda x: x@w.T, v, axes, gradients)
        expected = gradients @ (w/w.norm(dim=1, keepdim=True)).T
        torch.testing.assert_close(projections, expected)
        torch.testing.assert_close(norms, w.norm(dim=1))

    def test_local_normalized_probe_finite_difference(self):
        import torch
        torch.manual_seed(3)
        v = torch.randn(1, 4, dtype=torch.float64, requires_grad=True)
        w = torch.randn(3, 4, dtype=torch.float64)
        axes = torch.tensor(unit(np.random.default_rng(5).normal(size=(2, 3))), dtype=torch.float64)
        pool = lambda x: torch.nn.functional.normalize(x@w.T, dim=-1)
        score = lambda x: torch.sin(x).sum()
        g = torch.autograd.grad(score(v), v)[0]
        projections, _ = local_probe_projections(pool, v, axes, g)
        semantic = (pool(v)*axes[0]).sum()
        direction = torch.autograd.grad(semantic, v)[0]
        direction = direction/direction.norm()
        eps = 1e-5
        finite = (score(v+eps*direction)-score(v-eps*direction))/(2*eps)
        self.assertAlmostEqual(float(finite), float(projections[0, 0]), places=8)


if __name__ == '__main__':
    unittest.main()
