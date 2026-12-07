"""Write the shared SPOT subspace: u1 (from the MLP judge's H) + PCA, k = 16.

    uv run python scripts/build_spot_basis.py --out assets/spot_basis.npz

Same recipe as the 0.6 hybrid test: H from reward gradients at 20k train images
(seed 0), u1 = its top eigenvector, oriented so that moving along +u1 raises the
judge score. Use it as z = unit(clip_image_feature) @ basis (no centering).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from spot.geometry.subspace import eig_desc, hybrid_basis, preference_matrix, reward_gradients  # noqa: E402
from spot.reward.model import build_head  # noqa: E402
from spot.reward.train import load_split_tensors  # noqa: E402
from spot.utils.config import PILOT_FEATURES, REPO_ROOT  # noqa: E402


def main() -> None:
    """Build the k-column SPOT basis (u1 + PCA) from the judge's reward gradients and save it as .npz."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--judge", default=str(REPO_ROOT / "outputs/reward/mlp_medium.pt"))
    ap.add_argument("--features", default=str(REPO_ROOT / PILOT_FEATURES))
    ap.add_argument("--k", type=int, default=16)
    ap.add_argument("--n-anchors", type=int, default=20000)
    ap.add_argument("--out", default=str(REPO_ROOT / "assets/spot_basis.npz"))
    args = ap.parse_args()
    splits, _, _ = load_split_tensors(Path(args.features))
    fa, fb, ft, _ = splits["train"]
    # both images of every train pair, each with its own prompt (prompt features duplicated to match)
    imgs, txts = torch.cat([fa, fb]), torch.cat([ft, ft])
    ck = torch.load(args.judge, weights_only=False)
    head = build_head(dim=ck["dim"], **ck["spec"])
    head.load_state_dict(ck["state_dict"])
    head.requires_grad_(False)
    idx = torch.randperm(len(imgs), generator=torch.Generator().manual_seed(0))[: args.n_anchors]
    g = reward_gradients(head, imgs[idx], txts[idx])
    evals, U = eig_desc(preference_matrix(g))
    u1 = U[:, 0].float()
    if float(g.mean(0) @ u1) < 0:  # orient: +u1 = higher judge score
        u1 = -u1
    basis = hybrid_basis(u1, imgs, args.k)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, basis=basis.numpy().astype(np.float32), u1=u1.numpy().astype(np.float32),
             top1_share_of_H=np.float64(evals[0] / evals.sum()), k=np.int64(args.k),
             usage=np.array("z = normalize(clip_vit_l14_image_feature) @ basis; column 0 = u1 (+ = preferred)"))
    print(f"wrote {out}: basis {tuple(basis.shape)}, top1 share of H {float(evals[0] / evals.sum()):.3f}, "
          f"orthonormal err {float((basis.T @ basis - torch.eye(args.k)).abs().max()):.1e}")


if __name__ == "__main__":
    main()
