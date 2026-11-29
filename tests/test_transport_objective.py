"""Check the implemented feature objective against independent algebraic oracles."""
import unittest

import torch

from distillation.transport import Transport, preservation


class TransportObjectiveTests(unittest.TestCase):
    def setUp(self):
        self.dtype = torch.float64
        # Coordinates 0:3 form U; each prompt metric deliberately has a nullspace.
        self.u = torch.eye(5, dtype=self.dtype)[:, :3]
        self.roots = torch.stack([
            torch.diag(torch.tensor([2., 1., 0.], dtype=self.dtype)),
            torch.diag(torch.tensor([0., 3., 1.], dtype=self.dtype)),
        ])
        self.geometry = {'U': self.u, 'root': self.roots}

    def test_single_point_transport_equals_declared_quadratic_cost(self):
        # For two Dirac measures the debiased entropic terms cancel exactly.
        x = torch.tensor([[[1., 2., 3., 4., 5.]], [[2., -1., 4., 0., 2.]]], dtype=self.dtype)
        y = torch.tensor([[[0., -1., 7., 2., 8.]], [[1., 1., 1., 5., 7.]]], dtype=self.dtype)
        ids = torch.tensor([1, 0])  # Also check prompt-specific metric selection.
        d = (x - y)[:, 0, :3]
        h = self.roots[ids] @ self.roots[ids]
        expected = torch.einsum('bi,bij,bj->b', d, h, d).mean() / 3
        for epsilon in (0.05, 0.7):
            actual = Transport(epsilon)(x, y, self.geometry, ids)
            torch.testing.assert_close(actual, expected, rtol=1e-10, atol=1e-10)

    def test_matching_is_blind_to_prompt_metric_nullspace(self):
        x = torch.tensor([[[1., 2., 3., 4., 5.], [-1., 0., 7., 2., 3.]]], dtype=self.dtype)
        y = torch.tensor([[[0., 1., 2., 3., 4.], [2., -1., 1., 5., 6.]]], dtype=self.dtype)
        moved = x.clone()
        # Coordinate 2 is INSIDE U but has zero prompt-metric eigenvalue.
        # Coordinates 3 and 4 are outside U. Matching sees none of these shifts.
        moved[0, :, 2:] += torch.tensor([[10., 20., 30.], [-5., 7., 2.]], dtype=self.dtype)
        objective = Transport(0.2)
        actual = objective(moved, y, self.geometry, torch.tensor([0]))
        original = objective(x, y, self.geometry, torch.tensor([0]))
        torch.testing.assert_close(actual, original, rtol=1e-10, atol=1e-10)
        # Preservation also ignores the in-U direction, demonstrating the gap.
        only_in_u = x[0].clone()
        only_in_u[:, 2] += 100
        self.assertEqual(float(preservation(only_in_u, x[0], self.u)), 0.)
        self.assertGreater(float(preservation(moved[0], x[0], self.u)), 0.)

    def test_preservation_gradient_is_complement_projection(self):
        x = torch.tensor([[1., 2., 3., 4., 5.], [2., -1., 0., -3., 2.]],
                         dtype=self.dtype, requires_grad=True)
        reference = torch.zeros_like(x)
        loss = preservation(x, reference, self.u)
        expected = x.detach()[:, 3:].square().sum() / 2
        torch.testing.assert_close(loss, expected)
        gradient, = torch.autograd.grad(loss, x)
        oracle = torch.zeros_like(x)
        oracle[:, 3:] = 2 * x.detach()[:, 3:] / len(x)
        torch.testing.assert_close(gradient, oracle)

    def test_matching_and_preservation_feature_gradients_are_orthogonal(self):
        x = torch.tensor([[[1., 2., 3., 4., 5.], [-1., 0., 7., 2., 3.]]],
                         dtype=self.dtype, requires_grad=True)
        y = torch.tensor([[[0., 1., 2., 3., 4.], [2., -1., 1., 5., 6.]]], dtype=self.dtype)
        matching = Transport(0.2)(x, y, self.geometry, torch.tensor([0]))
        retaining = preservation(x[0], torch.zeros_like(x[0]), self.u)
        gm, = torch.autograd.grad(matching, x)
        gp, = torch.autograd.grad(retaining, x)
        self.assertGreater(float(gm.norm()), 0.)
        self.assertGreater(float(gp.norm()), 0.)
        torch.testing.assert_close(gm[..., 2:], torch.zeros_like(gm[..., 2:]), atol=1e-12, rtol=0)
        self.assertAlmostEqual(float((gm * gp).sum()), 0., places=12)


if __name__ == '__main__':
    unittest.main()
