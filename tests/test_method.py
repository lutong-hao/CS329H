import json
from pathlib import Path
import unittest
import torch
from torch import nn
from synthetic.world import World
from synthetic.models import Denoiser, sample
from synthetic.transport import fit_geometry, preservation, Transport


class OracleReward(nn.Module):
    def __init__(self, a):
        super().__init__()
        self.a = a

    def forward(self, x, c):
        return ((c @ self.a) * x).sum(-1)


class MethodTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        torch.manual_seed(42)
        self.cfg = json.loads(Path('configs/smoke.json').read_text())
        self.world = World(self.cfg)

    def test_style_is_reward_irrelevant_and_teacher_has_higher_expected_utility(self):
        w = self.world
        c = w.contexts['train']
        self.assertLess((w.styles @ w.A).abs().max().item(), 1e-5)
        scores = c @ w.A @ w.content.T
        st = (scores * (scores * self.cfg['beta_student']).softmax(-1)).sum(-1)
        te = (scores * (scores * self.cfg['beta_teacher']).softmax(-1)).sum(-1)
        self.assertTrue(torch.all(te >= st - 1e-6))

    def test_oracle_geometry_recovers_subspace_and_rank_one_prompt_cost(self):
        w = self.world
        c = w.contexts['train']
        x = w.sample(c, 'student', 16)
        geo = fit_geometry(OracleReward(w.A), x, c, self.cfg['rank'])
        p = geo['U'] @ geo['U'].T
        self.assertLess((p - w.U @ w.U.T).norm().item(), 1e-4)
        ev = torch.linalg.eigvalsh(geo['Hc'])
        self.assertLess(ev[:, :-1].abs().max().item(), 1e-5)
        delta = torch.randn(len(c), self.cfg['dim'])
        z = delta @ geo['U']
        cost = torch.einsum('ni,nij,nj->n', z, geo['Hc'], z) / self.cfg['rank']
        truth = ((c @ w.A) * delta).sum(-1).square() / self.cfg['rank']
        torch.testing.assert_close(cost, truth, atol=1e-5, rtol=1e-4)

    def test_penalty_protects_only_complement(self):
        u = self.world.U
        x = torch.randn(2, 8, self.cfg['dim'])
        shift = torch.randn(2, 8, u.shape[1]) @ u.T
        self.assertLess(preservation(x + shift, x, u).item(), 1e-10)
        v = self.world.V[:, 0]
        self.assertAlmostEqual(preservation(x + v, x, u).item(), 1.0, places=5)

    def test_sinkhorn_debias_and_gradient(self):
        x = torch.randn(1, 8, 2, dtype=torch.float64, requires_grad=True)
        y = torch.randn(1, 8, 2, dtype=torch.float64)
        geo = {'U': torch.eye(2, dtype=torch.float64),
               'root': torch.eye(2, dtype=torch.float64).unsqueeze(0)}
        ids = torch.tensor([0])
        loss = Transport(0.2)
        self.assertLess(abs(loss(x, x, geo, ids).item()), 1e-8)
        f = loss(x, y, geo, ids)
        g = torch.autograd.grad(f, x)[0]
        h = 1e-4
        xp, xm = x.detach().clone(), x.detach().clone()
        xp[0, 0, 0] += h
        xm[0, 0, 0] -= h
        fd = (loss(xp, y, geo, ids) - loss(xm, y, geo, ids)).item() / (2*h)
        # Sinkhorn iterations approximate the optimum; tolerate their numerical error.
        self.assertLess(abs(fd - g[0, 0, 0].item()), 0.015)

    def test_sampler_is_paired_and_differentiable(self):
        model = Denoiser(self.cfg['dim'], 16)
        c = self.world.contexts['train'][:2]
        noise = torch.randn(2, 4, self.cfg['dim'])
        a = sample(model, c, noise, 4)
        b = sample(model, c, noise, 4)
        torch.testing.assert_close(a, b)
        a.square().mean().backward()
        self.assertGreater(sum(p.grad.abs().sum().item() for p in model.parameters()), 0)
        self.assertTrue(all(torch.isfinite(p.grad).all() for p in model.parameters()))


if __name__ == '__main__':
    unittest.main()
