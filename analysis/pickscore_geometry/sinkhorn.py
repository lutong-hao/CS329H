"""The OT cost the distillation optimizes, copied so this folder runs on its own.

`Transport` is an unchanged copy of the class in Lutong's `distillation/transport.py`
(branch `lhao/training-artifacts`, commit 2d999b7): debiased Sinkhorn (GeomLoss) with cost
(z - z')ᵀ M (z - z') / k on the subspace U_k. `metric_roots` builds the four metrics this
analysis compares; it is not part of the pipeline.
"""
from __future__ import annotations

import math

import torch
from geomloss import SamplesLoss


class Transport:
    """Debiased Sinkhorn divergence between two image-feature sets under a per-prompt metric."""

    def __init__(self, epsilon):
        """``epsilon`` is the entropic regularization (GeomLoss blur = sqrt(epsilon))."""
        self.loss = SamplesLoss(loss="sinkhorn", p=2, blur=math.sqrt(epsilon),
                                debias=True, backend="tensorized", scaling=0.8)

    def __call__(self, x, y, geometry, ids, euclidean=False):
        """Mean OT cost between batches x [p, n, d] and y [p, m, d]; ``geometry`` holds U and per-prompt roots."""
        if euclidean:
            # Full-feature baseline cost ||x-y||^2/d, explicitly dimension-normalized.
            tx, ty = x * math.sqrt(2 / x.shape[-1]), y * math.sqrt(2 / y.shape[-1])
        else:
            u, roots = geometry["U"], geometry["root"][ids]
            scale = math.sqrt(2 / u.shape[1])
            tx = torch.bmm(x @ u, roots) * scale
            ty = torch.bmm(y @ u, roots) * scale
        # GeomLoss's default ground cost is 1/2 ||tx-ty||^2.
        # The transform makes this EXACTLY (z-z')^T Hc (z-z') / k.
        return self.loss(tx.contiguous(), ty.contiguous()).mean()


def psd_root(m):
    """Symmetric square root of a (batch of) PSD matrices; negative eigenvalues are clipped to 0."""
    ev, evec = torch.linalg.eigh((m + m.transpose(-1, -2)) / 2)
    return (evec * ev.clamp_min(0).sqrt().unsqueeze(-2)) @ evec.transpose(-1, -2)


def metric_roots(hc, kind="local", mix=0.5):
    """PSD roots [prompts, k, k] of the transport metric built from per-prompt H_c [prompts, k, k].

    local    per-prompt H_c (the pipeline). For PickScore this is ~rank 1 per prompt,
             because every image of a prompt has gradient ~T * t(prompt).
    global   the prompt-averaged H_c, one full-rank metric on U_k for every prompt.
    mix      mix * local + (1 - mix) * global.
    subspace (tr(global) / k) * I: isotropic on U_k.
    All four have the same average trace, so a weight tuned for one is comparable.
    """
    hc = hc.double()
    if kind == "local":
        m = hc
    else:
        mean = hc.mean(0, keepdim=True)
        k = hc.shape[-1]
        if kind == "global":
            m = mean.expand_as(hc)
        elif kind == "mix":
            m = mix * hc + (1 - mix) * mean
        elif kind == "subspace":
            m = (torch.eye(k, dtype=hc.dtype, device=hc.device)
                 * mean.diagonal(dim1=-2, dim2=-1).sum(-1)[..., None, None] / k).expand_as(hc)
        else:
            raise ValueError(f"Unknown metric {kind}")
    return psd_root(m).float()
