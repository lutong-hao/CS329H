from __future__ import annotations

import math
import torch
from torch import nn


class Reward(nn.Module):
    """Score a synthetic sample conditioned on its context for pairwise comparisons."""
    def __init__(self, dim, hidden):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(2 * dim, hidden), nn.SiLU(),
                                 nn.Linear(hidden, hidden), nn.SiLU(), nn.Linear(hidden, 1))

    def forward(self, x, c):
        return self.net(torch.cat([x, c], -1)).squeeze(-1)


class BilinearReward(nn.Module):
    """Learn every entry of W from comparisons; no oracle basis or rank is given."""
    def __init__(self, dim):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(dim, dim) * 0.01)

    def forward(self, x, c):
        return ((c @ self.weight) * x).sum(-1)


class LowRankBilinearReward(nn.Module):
    def __init__(self, dim, rank):
        super().__init__()
        self.prompt = nn.Linear(dim, rank, bias=False)
        self.item = nn.Linear(dim, rank, bias=False)

    def forward(self, x, c):
        return (self.prompt(c) * self.item(x)).sum(-1)


class Denoiser(nn.Module):
    """Predict diffusion velocity from the noisy sample, context and Fourier time features."""
    """Conditional vector diffusion, with stable velocity prediction."""
    def __init__(self, dim, hidden, depth=2):
        super().__init__()
        self.register_buffer("frequencies", torch.exp(torch.linspace(0, math.log(1000), 8)))
        layers = [nn.Linear(2 * dim + 16, hidden), nn.SiLU()]
        for _ in range(depth - 1):
            layers.extend([nn.Linear(hidden, hidden), nn.SiLU()])
        layers.append(nn.Linear(hidden, dim))
        self.net = nn.Sequential(*layers)

    def forward(self, x, c, t):
        phases = t[:, None] * self.frequencies[None, :]
        return self.net(torch.cat([x, c, phases.sin(), phases.cos()], -1))


def schedule(t):
    """Return the signal and noise scales for the cosine schedule."""
    a = torch.cos((t + 0.008) / 1.008 * math.pi / 2).square()
    a = (a / math.cos(0.008 / 1.008 * math.pi / 2) ** 2).clamp(0, 1)
    return a.sqrt(), (1 - a).sqrt()


def diffusion_loss(model, x0, c):
    """Compute the velocity-prediction loss at random times and Gaussian noise draws."""
    t = torch.rand(len(x0), device=x0.device)
    a, s = schedule(t)
    noise = torch.randn_like(x0)
    xt = a[:, None] * x0 + s[:, None] * noise
    v = a[:, None] * noise - s[:, None] * x0
    return (model(xt, c, t) - v).square().mean()


def sample(model, c, noise, steps):
    """Deterministic DDIM, with gradients through EVERY reverse step.

    Equal initial noise gives the coupling used by the preservation penalty.
    Calling code, not this function, controls torch.no_grad for frozen models.
    """
    shape = noise.shape
    x = noise.reshape(-1, shape[-1])
    cc = c[:, None, :].expand(shape).reshape_as(x)
    times = torch.linspace(1, 0, steps + 1, device=x.device)
    for index in range(steps):
        t, tn = times[index], times[index + 1]
        a, s = schedule(t)
        an, sn = schedule(tn)
        v = model(x, cc, t.expand(len(x)))
        x0 = a * x - s * v
        eps = s * x + a * v
        x = an * x0 + sn * eps
    return x.reshape(shape)


def freeze(model):
    """Switch a fitted component to evaluation mode and disable parameter gradients."""
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model
