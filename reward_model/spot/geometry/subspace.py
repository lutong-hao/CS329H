"""Preference-sensitive subspace (TODO 0.5 / 0.6).

H = mean_i g_i g_iᵀ,  g_i = ∇_f r_psi(f, c) at anchor image features f_i.
Top-k eigenvectors U_k of H = directions where the reward is most sensitive.
For 0.6 we compare U_k against PCA and random k-dim projections by retraining
a reward head that only sees z = U_kᵀ v (v = unit-normalized image feature).
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def reward_gradients(model: nn.Module, f_img: torch.Tensor, f_txt: torch.Tensor, batch: int = 2048) -> torch.Tensor:
    """g = d r(f, c) / d f for each row (w.r.t. the RAW cached image feature)."""
    model.eval()
    out = []
    for i in range(0, len(f_img), batch):
        f = f_img[i: i + batch].clone().requires_grad_(True)
        (g,) = torch.autograd.grad(model(f, f_txt[i: i + batch]).sum(), f)
        out.append(g.detach())
    return torch.cat(out)


def preference_matrix(grads: torch.Tensor) -> torch.Tensor:
    """H = E[g gᵀ] (d x d, symmetric PSD), in float64 for a stable eigendecomposition."""
    g = grads.double()
    return g.T @ g / len(g)


def eig_desc(h: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Eigenvalues (descending, clipped at 0) and matching eigenvectors as columns."""
    evals, evecs = torch.linalg.eigh(h)
    order = torch.argsort(evals, descending=True)
    return evals[order].clamp_min(0), evecs[:, order]


def k_for_energy(evals: torch.Tensor, threshold: float) -> int:
    """Smallest k whose top-k eigenvalues hold >= threshold of the total."""
    frac = torch.cumsum(evals, 0) / evals.sum()
    # searchsorted gives the 0-based index of the first cumulative share >= threshold; +1 makes it a count
    return int(torch.searchsorted(frac, torch.tensor(threshold, dtype=frac.dtype)).item() + 1)


def pca_basis(v: torch.Tensor, k: int) -> torch.Tensor:
    """Top-k principal directions of (centered) unit-normalized image features."""
    x = (v - v.mean(0)).double()
    _, _, vh = torch.linalg.svd(x, full_matrices=False)
    return vh[:k].T.float()


def random_basis(d: int, k: int, seed: int) -> torch.Tensor:
    """Random orthonormal d x k basis (QR of a seeded Gaussian matrix), the chance-level baseline."""
    g = torch.Generator().manual_seed(seed)
    q, _ = torch.linalg.qr(torch.randn(d, k, generator=g, dtype=torch.float64))
    return q.float()


class ProjectedReward(nn.Module):
    """Reward head that sees the image only through a fixed projection U (d x k),
    plus the full prompt feature (prompt alone cannot rank two images for the same prompt)."""

    def __init__(self, basis: torch.Tensor, hidden: int = 256, dropout: float = 0.1):
        """Store U as a fixed (non-trained) buffer and build a one-hidden-layer MLP on [Uᵀv, c]."""
        super().__init__()
        d, k = basis.shape
        self.register_buffer("U", basis.float())
        self.scale = float(np.sqrt(d))  # unit vectors have ~1/sqrt(d) entries; bring to O(1)
        self.net = nn.Sequential(nn.Linear(k + d, hidden), nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden, 1))

    def forward(self, f_img: torch.Tensor, f_txt: torch.Tensor) -> torch.Tensor:
        """Reward per row, shape [n], from the projected unit image feature and the unit prompt feature."""
        z = F.normalize(f_img.float(), dim=-1) @ self.U
        c = F.normalize(f_txt.float(), dim=-1)
        return self.net(torch.cat([z, c], -1) * self.scale).squeeze(-1)


def hybrid_basis(u1: torch.Tensor, v: torch.Tensor, k: int) -> torch.Tensor:
    """SPOT basis: the preference direction u1 plus the top (k-1) PCA directions of
    unit image features with u1 projected out, orthonormalized (d x k). Column 0 is ±u1."""
    u1 = F.normalize(u1.reshape(-1, 1).float(), dim=0)
    v = F.normalize(v.float(), dim=-1)
    # PCA after removing each feature's u1 component, so the extra directions are orthogonal to u1
    rest = pca_basis(v - (v @ u1) @ u1.T, k - 1)
    q, _ = torch.linalg.qr(torch.cat([u1, rest], 1).double())
    q = q.float()
    return q * torch.sign((q[:, 0] * u1[:, 0]).sum())  # keep column 0 = +u1 (QR may flip signs)
