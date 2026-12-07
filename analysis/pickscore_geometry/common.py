"""Shared loaders for the PickScore geometry analysis (CPU only, no model weights).

data/emb_pickscore_fp16.npz holds unit PickScore_v1 (CLIP-H) embeddings, i.e. the
normalized output AFTER visual_projection. The distillation pipeline instead uses
the 1280-d pooled feature BEFORE the projection; `inspect_geometry.py` checks the
main claims in that space on a real geometry.pt.

Layout (see the `layout` field in the file):
  t  [5000 Pick-a-Pic train prompts | 318 validation_unique prompts | 588 comparison-image prompts]
  v  [318 val image A | 318 val image B | 588 comparison images]
  val_label_a   True when image A won (ties dropped)
  comp_group    prompt index (0..49) for each comparison image
  comp_method   sdxl / sd15 / sft for the 45 prompts with all 12 images; "unknown" otherwise
The comparison images are Lutong's SDXL / SD1.5 / SD1.5-SFT samples (4 per method per
prompt). Method labels were recovered from the page's column order and match its
PickScore ordering (SDXL > SFT > SD1.5).
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
DATA = HERE / "data/emb_pickscore_fp16.npz"
RESULTS = HERE / "results"
FIGS = HERE / "figs"
N_TRAIN, N_VAL = 5000, 318


@dataclass
class Embeddings:
    """All embeddings and labels from data/emb_pickscore_fp16.npz, as float64 tensors (see the module docstring)."""

    T: float                 # PickScore logit scale exp(logit_scale)
    t_train: torch.Tensor    # [5000, 1024] text embeddings of train prompts
    t_val: torch.Tensor      # [318, 1024]
    va: torch.Tensor         # [318, 1024]
    vb: torch.Tensor
    y: torch.Tensor          # [318] 1.0 when A won
    t_comp: torch.Tensor     # [588, 1024] prompt embedding per comparison image
    v_comp: torch.Tensor     # [588, 1024]
    group: np.ndarray        # [588]
    method: np.ndarray       # [588]


def load() -> Embeddings:
    """Load data/emb_pickscore_fp16.npz and split it into train / validation / comparison blocks."""
    z = np.load(DATA)
    f = lambda a: torch.from_numpy(a.astype(np.float32)).double()  # noqa: E731
    t, v = f(z["t"]), f(z["v"])
    # fp16 storage: renormalize so every vector is exactly unit length again
    t, v = t / t.norm(dim=-1, keepdim=True), v / v.norm(dim=-1, keepdim=True)
    return Embeddings(
        T=float(z["T"]), t_train=t[:N_TRAIN], t_val=t[N_TRAIN:N_TRAIN + N_VAL],
        va=v[:N_VAL], vb=v[N_VAL:2 * N_VAL], y=torch.from_numpy(z["val_label_a"].astype(np.float64)),
        t_comp=t[N_TRAIN + N_VAL:], v_comp=v[2 * N_VAL:], group=z["comp_group"], method=z["comp_method"])


def score(T, t, v):
    """PickScore for unit embeddings: T * <t, v>."""
    return T * (t * v).sum(-1)


def tangent_grad(T, t, v):
    """Gradient of PickScore w.r.t. the unit image embedding, on the sphere's tangent plane."""
    return T * (t - (t * v).sum(-1, keepdim=True) * v)


def eig_desc(M):
    """Eigenvalues (descending, clipped at 0) and eigenvectors (as columns) of a symmetric matrix."""
    ev, U = torch.linalg.eigh((M + M.T) / 2)
    return ev.flip(0).clamp_min(0), U.flip(1)


def second_moment(G):
    """E[g gᵀ] over the rows of G, in float64."""
    G = G.double()
    return G.T @ G / len(G)


def complete_prompts(e: Embeddings):
    """Indices of the 45 prompts with 4 SDXL, 4 SD1.5, 4 SFT images: {gid: {method: idx}}."""
    out = {}
    for gid in np.unique(e.group):
        idx = np.where(e.group == gid)[0]
        if (e.method[idx] != "unknown").all():
            out[int(gid)] = {m: idx[e.method[idx] == m] for m in ("sdxl", "sd15", "sft")}
    return out


def write_json(path: Path, value) -> None:
    """Write ``value`` as indented JSON, creating the folder if needed."""
    import json

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2) + "\n")
