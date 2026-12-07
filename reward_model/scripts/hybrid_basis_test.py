"""Follow-up to structure_tests C: is "global direction u1 + PCA for the rest" as good as top-k U?

    uv run python scripts/hybrid_basis_test.py
Writes outputs/structure/hybrid.json / .md. 3 seeds per cell.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from spot.geometry.subspace import ProjectedReward, eig_desc, pca_basis, preference_matrix, reward_gradients  # noqa: E402
from spot.reward.model import build_head  # noqa: E402
from spot.reward.train import evaluate, load_split_tensors, train_head  # noqa: E402
from spot.utils import load_config, set_seed  # noqa: E402
from spot.utils.config import PILOT_FEATURES, require, resolve  # noqa: E402

SEEDS = (0, 1, 2)


def main() -> None:
    """Compare top-k eigenvectors of H against u1 + (k-1) PCA directions as projected-head bases; write json/md."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--features", default=PILOT_FEATURES, help="CLIP-L features (default: the 30k pilot subset)")
    ap.add_argument("--reward-dir", default="outputs/reward", help="heads from train_reward.py")
    ap.add_argument("--out", default="outputs/structure")
    args = ap.parse_args()
    require(resolve(args.features) / "image_features.npz", hint="run scripts/make_feature_subset.py first")
    require(resolve(args.reward_dir) / "mlp_medium.pt", hint="run scripts/train_reward.py first")
    cfg = load_config()
    rc = dict(cfg["reward"])
    splits, dim, _ = load_split_tensors(resolve(args.features))
    fa, fb, ft, _ = splits["train"]
    imgs, txts = torch.cat([fa, fb]), torch.cat([ft, ft])
    ck = torch.load(resolve(args.reward_dir) / "mlp_medium.pt", weights_only=False)
    head = build_head(dim=ck["dim"], **ck["spec"])
    head.load_state_dict(ck["state_dict"])
    head.requires_grad_(False)
    idx = torch.randperm(len(imgs), generator=torch.Generator().manual_seed(0))[:20000]
    _, U = eig_desc(preference_matrix(reward_gradients(head, imgs[idx], txts[idx])))
    U = U.float()
    u1 = U[:, :1]
    v = F.normalize(imgs, dim=-1)
    pca_rest = pca_basis(v - (v @ u1) @ u1.T, 32)  # PCA of features with u1 projected out

    def acc(basis):
        """Test accuracy of a ProjectedReward on ``basis``, one value per seed."""
        out = []
        for s in SEEDS:
            set_seed(s)
            m, _ = train_head(ProjectedReward(basis), splits, rc, s, log=lambda x: None)
            out.append(evaluate(m, splits["test"], n_boot=0)["accuracy"])
        return out

    res = {}
    for k in (2, 4, 8, 16, 32):
        hyb, _ = torch.linalg.qr(torch.cat([u1, pca_rest[:, : k - 1]], 1).double())  # orthonormal basis, u1 first
        res[k] = {"top_k_U": acc(U[:, :k]), "u1_plus_pca": acc(hyb.float())}
        print(k, {a: round(float(np.mean(b)), 3) for a, b in res[k].items()}, flush=True)
    out = resolve(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "hybrid.json").write_text(json.dumps(res, indent=2))
    L = ["| k | top-k preference U | u1 + (k−1) PCA directions |", "|---:|---:|---:|"]
    for k, r in res.items():
        L.append(f"| {k} | {np.mean(r['top_k_U']):.3f} ± {np.std(r['top_k_U']):.3f} | "
                 f"{np.mean(r['u1_plus_pca']):.3f} ± {np.std(r['u1_plus_pca']):.3f} |")
    (out / "hybrid.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
