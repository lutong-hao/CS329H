import unittest
import torch
from synthetic.closeness import directions, sliced_w2_squared


class ClosenessTests(unittest.TestCase):
    def test_identity_permutation_and_known_translation(self):
        torch.manual_seed(47)
        x = torch.randn(3, 16, 2)
        basis = directions(2)
        self.assertEqual(sliced_w2_squared(x, x, basis).item(), 0.)
        self.assertEqual(sliced_w2_squared(x, x[:, torch.randperm(16)], basis).item(), 0.)
        shift = torch.tensor([2., -1.])
        # Uniform directions in 2D average squared projections to ||shift||²/2.
        self.assertAlmostEqual(sliced_w2_squared(x, x + shift, basis).item(), 2.5, places=5)

    def test_conditioning_and_coupling_upper_bound(self):
        x = torch.tensor([[[-1., 0.]], [[1., 0.]]])
        y = x.flip(0)
        basis = directions(2)
        self.assertAlmostEqual(sliced_w2_squared(x, y, basis).item(), 2., places=5)
        # Pooling prompts would spuriously make these opposite conditionals equal.
        self.assertEqual(sliced_w2_squared(x.reshape(1, 2, 2), y.reshape(1, 2, 2), basis).item(), 0.)
        torch.manual_seed(48)
        x, y = torch.randn(3, 20, 6), torch.randn(3, 20, 6)
        basis = directions(6)
        optimum = sliced_w2_squared(x, y, basis)
        paired = ((x-y) @ basis).square().mean()
        self.assertLessEqual(optimum.item(), paired.item() + 1e-6)


if __name__ == '__main__':
    unittest.main()
