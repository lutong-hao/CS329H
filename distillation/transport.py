from __future__ import annotations

import math
import torch
from geomloss import SamplesLoss


def reward_gradients(reward, x, c, batch=1024):
    """Differentiate each scalar reward with respect to its image or synthetic feature vector."""
    shape = x.shape
    xx = x.reshape(-1, shape[-1])
    cc = c[:, None, :].expand(shape).reshape_as(xx)
    gradients = []
    for start in range(0, len(xx), batch):
        f = xx[start:start + batch].detach().requires_grad_(True)
        with torch.enable_grad():
            g = torch.autograd.grad(reward(f, cc[start:start + batch]).sum(), f)[0]
        gradients.append(g.detach())
    return torch.cat(gradients).reshape(shape)


def fit_geometry(reward, anchors, c, k):
    """Fit the global top-k gradient subspace and each prompt’s metric square root."""
    g = reward_gradients(reward, anchors, c)
    # The uncentered second moment retains a preference direction shared across prompts.
    h = torch.einsum("nld,nle->de", g, g) / (g.shape[0] * g.shape[1])
    eigenvalues, eigenvectors = torch.linalg.eigh(h.cpu())
    u = eigenvectors[:, -k:].to(g.device)
    gp = g @ u
    hc = torch.einsum("nlk,nlj->nkj", gp, gp) / g.shape[1]
    # Numerical PSD square root only: no ridge changes the specified cost.
    ev, evec = torch.linalg.eigh(hc.cpu())
    root = ((evec * ev.clamp_min(0).sqrt().unsqueeze(-2)) @ evec.transpose(-1, -2)).to(g.device)
    return {"U": u.detach(), "H": h.detach(), "Hc": hc.detach(),
            "root": root.detach(), "eigenvalues": eigenvalues.flip(0).tolist()}


class Transport:
    """Compute the mean debiased Sinkhorn loss across matched prompt batches."""
    def __init__(self, epsilon, metric="local", local_weight=0.5):
        self.metric, self.local_weight = metric, local_weight
        self.loss = SamplesLoss(loss="sinkhorn", p=2, blur=math.sqrt(epsilon),
                                debias=True, backend="tensorized", scaling=0.8)

    def __call__(self, x, y, geometry, ids, euclidean=False):
        if euclidean or self.metric == "euclidean":
            # Full-feature baseline cost ||x-y||^2/d, explicitly dimension-normalized.
            tx, ty = x * math.sqrt(2 / x.shape[-1]), y * math.sqrt(2 / y.shape[-1])
        else:
            u, roots = geometry["U"], geometry["root"][ids]
            if self.metric in {"global", "mixture"}:
                global_h = geometry["global_Hc"].expand(len(ids), -1, -1)
                h = global_h if self.metric == "global" else (
                    self.local_weight * (roots @ roots.transpose(-1, -2)) + (1 - self.local_weight) * global_h)
                ev, vectors = torch.linalg.eigh(h)
                roots = (vectors * ev.clamp_min(0).sqrt().unsqueeze(-2)) @ vectors.transpose(-1, -2)
            scale = math.sqrt(2 / u.shape[1])
            tx = torch.bmm(x @ u, roots) * scale
            ty = torch.bmm(y @ u, roots) * scale
        # GeomLoss's default ground cost is 1/2 ||tx-ty||^2.
        # The transform makes this EXACTLY (z-z')^T Hc (z-z') / k.
        return self.loss(tx.contiguous(), ty.contiguous()).mean()


def preservation(x, original, u):
    """Average squared displacement outside the columns of the orthonormal basis u."""
    difference = x - original
    complement = difference - (difference @ u) @ u.T
    return complement.square().sum(-1).mean()
