"""Prompt-conditioned Bradley–Terry reward heads (TODO 0.4).

r_psi(x, c) = h_psi(f(x), c), with f(x) the frozen CLIP image feature and c the
CLIP text feature. Both are L2-normalized inside the head, so the reward
gradient used later for the preference geometry (TODO 0.5) is taken with respect
to the raw cached feature f(x).

    P(a > b | c) = sigmoid(r(a, c) - r(b, c))
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def _unit(x: torch.Tensor) -> torch.Tensor:
    """L2-normalize along the last dimension, in float32."""
    return F.normalize(x.float(), dim=-1)


class ClipScore(nn.Module):
    """Baseline 0: cosine similarity between image and prompt. No parameters to train."""

    def forward(self, f_img: torch.Tensor, f_txt: torch.Tensor) -> torch.Tensor:
        """Cosine similarity per row, shape [n]."""
        return (_unit(f_img) * _unit(f_txt)).sum(-1)


class LinearReward(nn.Module):
    """r = w·v + u·(v ⊙ c) + b·cos(v, c): linear in the image feature, prompt-aware via v ⊙ c."""

    def __init__(self, dim: int):
        """One linear layer on [v, v ⊙ c] plus a learned scale on cos(v, c)."""
        super().__init__()
        self.lin = nn.Linear(2 * dim, 1)
        self.cos_scale = nn.Parameter(torch.tensor(1.0))

    def forward(self, f_img: torch.Tensor, f_txt: torch.Tensor) -> torch.Tensor:
        """Reward per row, shape [n]."""
        v, c = _unit(f_img), _unit(f_txt)
        return self.lin(torch.cat([v, v * c], -1)).squeeze(-1) + self.cos_scale * (v * c).sum(-1)


class MLPReward(nn.Module):
    """Nonlinear head on [v, c, v ⊙ c] with smooth (GELU) activations, so reward
    gradients w.r.t. the image feature are well behaved for TODO 0.5."""

    def __init__(self, dim: int, hidden: list[int], dropout: float = 0.1):
        """Stack Linear-GELU-Dropout layers of the given widths, plus a learned scale on cos(v, c)."""
        super().__init__()
        layers, d = [], 3 * dim
        for h in hidden:
            layers += [nn.Linear(d, h), nn.GELU(), nn.Dropout(dropout)]
            d = h
        layers.append(nn.Linear(d, 1))
        self.net = nn.Sequential(*layers)
        self.cos_scale = nn.Parameter(torch.tensor(1.0))

    def forward(self, f_img: torch.Tensor, f_txt: torch.Tensor) -> torch.Tensor:
        """Reward per row, shape [n]."""
        v, c = _unit(f_img), _unit(f_txt)
        return self.net(torch.cat([v, c, v * c], -1)).squeeze(-1) + self.cos_scale * (v * c).sum(-1)


class BilinearReward(nn.Module):
    """Linear head plus a full low-rank prompt-image interaction:

        r = w·v + u·(v ⊙ c) + s·cos(v, c) + (Aᵀc)·(Bᵀv)      [+ MLP([v, c, v ⊙ c]) if hidden]

    For a fixed prompt the linear part is a prompt-dependent preference direction
    w(c) = w + u ⊙ c + s·c + B Aᵀ c, so rank R controls how far the direction may
    move with the prompt. B starts at zero (LoRA-style), so training starts from the
    linear head exactly."""

    def __init__(self, dim: int, rank: int, hidden: list[int] | None = None, dropout: float = 0.1):
        """Linear base head, low-rank factors A, B (dim x rank) and an optional MLP branch."""
        super().__init__()
        self.base = LinearReward(dim)
        self.A = nn.Parameter(torch.randn(dim, rank) / dim ** 0.5)
        self.B = nn.Parameter(torch.zeros(dim, rank))
        self.mlp = None
        if hidden:
            layers, d = [], 3 * dim
            for h in hidden:
                layers += [nn.Linear(d, h), nn.GELU(), nn.Dropout(dropout)]
                d = h
            self.mlp = nn.Sequential(*layers, nn.Linear(d, 1))

    def forward(self, f_img: torch.Tensor, f_txt: torch.Tensor) -> torch.Tensor:
        """Reward per row, shape [n]."""
        v, c = _unit(f_img), _unit(f_txt)
        # times sqrt(dim): projections of unit vectors are O(1/sqrt(dim)), so this brings the term to O(1)
        r = self.base(f_img, f_txt) + ((c @ self.A) * (v @ self.B)).sum(-1) * self.A.shape[0] ** 0.5
        if self.mlp is not None:
            r = r + self.mlp(torch.cat([v, c, v * c], -1)).squeeze(-1)
        return r


def build_head(kind: str, dim: int, hidden: list[int] | None = None, dropout: float = 0.1,
               rank: int = 64) -> nn.Module:
    """Construct a reward head by name: clip_score, linear, mlp or bilinear."""
    if kind == "clip_score":
        return ClipScore()
    if kind == "linear":
        return LinearReward(dim)
    if kind == "mlp":
        return MLPReward(dim, hidden or [512, 256], dropout)
    if kind == "bilinear":
        return BilinearReward(dim, rank, hidden, dropout)
    raise ValueError(f"unknown reward head {kind!r}")


def bt_loss(r_a: torch.Tensor, r_b: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Bradley–Terry negative log-likelihood; y = 1 means A preferred."""
    return F.binary_cross_entropy_with_logits(r_a - r_b, y.float())
