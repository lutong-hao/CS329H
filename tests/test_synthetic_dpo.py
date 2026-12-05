import copy
import math
import unittest
import torch
from torch.nn import functional as F
from synthetic.dpo import epsilon_error, preference_logits
from synthetic.models import Denoiser, freeze, schedule


class DPOTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        torch.manual_seed(80)
        self.reference = freeze(Denoiser(4, 16))
        self.model = copy.deepcopy(self.reference).requires_grad_(True)
        self.c, self.a, self.b, self.noise = [torch.randn(8, 4) for _ in range(4)]
        self.t = torch.linspace(.02, .98, 8)

    def test_epsilon_conversion_matches_weighted_velocity_error(self):
        alpha, sigma = schedule(self.t)
        noisy = alpha[:, None]*self.a + sigma[:, None]*self.noise
        target_v = alpha[:, None]*self.noise - sigma[:, None]*self.a
        expected = alpha.square() * (self.model(noisy, self.c, self.t)-target_v).square().mean(-1)
        actual = epsilon_error(self.model, self.a, self.c, self.t, self.noise)
        torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-5)

    def test_initial_loss_and_reference_freezing(self):
        logits, _, _ = preference_logits(self.model, self.reference, self.c, self.a, self.b,
                                         self.t, self.noise, 10.)
        torch.testing.assert_close(logits, torch.zeros_like(logits))
        loss = -F.logsigmoid(logits).mean()
        self.assertAlmostEqual(loss.item(), math.log(2), places=6)
        loss.backward()
        self.assertGreater(sum(p.grad.abs().sum().item() for p in self.model.parameters()), 0.)
        self.assertTrue(all(p.grad is None for p in self.reference.parameters()))

    def test_pair_swap_and_observed_labels(self):
        with torch.no_grad():
            list(self.model.parameters())[-1].add_(.1)
        def logits(a, b):
            return preference_logits(self.model, self.reference, self.c, a, b, self.t, self.noise, 3.)[0]
        score = logits(self.a, self.b)
        torch.testing.assert_close(score, -logits(self.b, self.a))
        y = torch.tensor([0., 1.]*4)
        observed = F.binary_cross_entropy_with_logits(score, y)
        ordered = -F.logsigmoid((2*y-1)*score).mean()
        torch.testing.assert_close(observed, ordered)

    def test_gradient_moves_winner_relative_to_loser(self):
        args = (self.c, self.a, self.b, self.t, self.noise, 1.)
        optimizer = torch.optim.SGD(self.model.parameters(), lr=1e-3)
        initial, _, _ = preference_logits(self.model, self.reference, *args)
        (-F.logsigmoid(initial).mean()).backward()
        optimizer.step()
        after, _, _ = preference_logits(self.model, self.reference, *args)
        self.assertGreater(after.mean().item(), initial.mean().item())


if __name__ == '__main__':
    unittest.main()
