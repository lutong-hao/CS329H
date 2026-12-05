"""CPU check of the real OT loss with direct versus feature-replayed gradients.

This does not exercise the diffusion sampler, CUDA, or pretrained encoders.
"""
import unittest

import torch

from synthetic.transport import Transport, preservation


class ReplayTests(unittest.TestCase):
    def test_replay_matches_direct_and_fixed_batch_can_fit(self):
        torch.manual_seed(329)
        dtype = torch.float64
        inputs = torch.eye(2, dtype=dtype)
        model = torch.nn.Linear(2, 4, bias=False).to(dtype)
        u = torch.eye(4, dtype=dtype)[:, :2]
        geometry = {"U": u, "root": torch.eye(2, dtype=dtype)[None]}
        ids = torch.tensor([0])
        reference = model(inputs).detach()
        target = reference + torch.tensor([1., -.5, 0., 0.], dtype=dtype)
        transport = Transport(.05)

        def objective(x):
            return transport(x[None], target[None], geometry, ids) + preservation(x, reference, u)

        initial = float(objective(model(inputs)).detach())
        objective(model(inputs)).backward()
        direct = model.weight.grad.clone()
        model.zero_grad(set_to_none=True)
        x = model(inputs).detach().requires_grad_(True)
        feature_grad = torch.autograd.grad(objective(x), x)[0]
        for i in range(2):
            (model(inputs[i:i+1]) * feature_grad[i:i+1]).sum().backward()
        torch.testing.assert_close(model.weight.grad, direct, atol=1e-10, rtol=1e-8)

        optimizer = torch.optim.AdamW(model.parameters(), lr=.05, weight_decay=0.)
        for _ in range(100):
            optimizer.zero_grad(set_to_none=True)
            x = model(inputs).detach().requires_grad_(True)
            feature_grad = torch.autograd.grad(objective(x), x)[0]
            for i in range(2):
                (model(inputs[i:i+1]) * feature_grad[i:i+1]).sum().backward()
            optimizer.step()
        final = float(objective(model(inputs)).detach())
        print(f"CPU surrogate fixed-batch loss: {initial:.8f} -> {final:.8f}")
        self.assertLess(final, initial * .01)


if __name__ == "__main__":
    unittest.main()
