"""Is H = E[g gᵀ] just one global direction? (follow-up to TODO 0.6)

    uv run python scripts/gradient_diagnostics.py --heads linear mlp_medium

For each reward head: share of tr(H) explained by the mean gradient, how many
directions the *centered* H (prompt/image-specific variation) needs, and how much
the gradient changes when the prompt is shuffled. Writes outputs/subspace/gradient_diagnostics.json.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from spot.geometry.subspace import eig_desc, preference_matrix, reward_gradients  # noqa: E402
from spot.reward.model import build_head  # noqa: E402
from spot.reward.train import load_split_tensors  # noqa: E402
from spot.utils.config import PILOT_FEATURES, REPO_ROOT  # noqa: E402


def main() -> None:
    """For each head, compute the three gradient diagnostics on train anchors and write them to JSON."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", default=str(REPO_ROOT / PILOT_FEATURES))
    ap.add_argument("--reward-dir", default=str(REPO_ROOT / "outputs/reward"))
    ap.add_argument("--heads", nargs="+", default=["linear", "mlp_medium"])
    ap.add_argument("--n-anchors", type=int, default=20000)
    ap.add_argument("--out", default=str(REPO_ROOT / "outputs/subspace/gradient_diagnostics.json"))
    args = ap.parse_args()
    splits, _, _ = load_split_tensors(Path(args.features))
    fa, fb, ft, _ = splits["train"]
    imgs, txts = torch.cat([fa, fb]), torch.cat([ft, ft])  # both images of each pair, each with its prompt
    idx = torch.randperm(len(imgs), generator=torch.Generator().manual_seed(0))[: args.n_anchors]
    perm = torch.randperm(len(idx), generator=torch.Generator().manual_seed(1))
    out = {}
    for name in args.heads:
        ck = torch.load(Path(args.reward_dir) / f"{name}.pt", weights_only=False)
        h = build_head(dim=ck["dim"], **ck["spec"])
        h.load_state_dict(ck["state_dict"])
        h.requires_grad_(False)
        g = reward_gradients(h, imgs[idx], txts[idx]).double()
        H = preference_matrix(g)
        m = g.mean(0)
        evc, _ = eig_desc(H - torch.outer(m, m))  # centered H = covariance of g
        fr = torch.cumsum(evc, 0) / evc.sum()
        g_shuf = reward_gradients(h, imgs[idx], txts[idx][perm]).double()  # same images, prompts shuffled
        out[name] = {
            "mean_gradient_share_of_H": float(m @ m / H.trace()),
            "centered_H_k_for_50_80_90": [int(torch.searchsorted(fr, torch.tensor(t, dtype=fr.dtype)) + 1) for t in (0.5, 0.8, 0.9)],
            "cos_grad_vs_shuffled_prompt": float(F.cosine_similarity(g, g_shuf).mean()),
        }
        print(name, out[name])
    Path(args.out).write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
