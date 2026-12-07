"""Is the one dominant preference direction a property of the DATA or of our JUDGE? (follow-up to 0.6)

    uv run python scripts/structure_tests.py

A. Prompt dependence: image-only judge vs. prompt-aware judge (3 seeds), and the
   prompt-aware judge evaluated with shuffled prompts.
B. Learning curve: judge trained on 3k/6k/12k/24k pairs -> test accuracy and how
   much of H is the single mean-gradient direction.
C. Beyond the global direction: heads that see directions 2..k+1 only (global u1
   removed), vs. top-k, PCA-k, random-k; plus a full head on features with u1
   projected out.
Writes outputs/structure/results.json and results.md.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from spot.geometry.subspace import (  # noqa: E402
    ProjectedReward, eig_desc, pca_basis, preference_matrix, random_basis, reward_gradients)
from spot.reward.model import build_head  # noqa: E402
from spot.reward.train import evaluate, load_split_tensors, train_head  # noqa: E402
from spot.utils import load_config, set_seed  # noqa: E402
from spot.utils.config import PILOT_FEATURES, require, resolve  # noqa: E402

SEEDS = (0, 1, 2)


class ImageOnly(nn.Module):
    """Same MLP as mlp_medium but the prompt is never shown."""

    def __init__(self, d: int, hidden=(512, 256), dropout: float = 0.1):
        """Build the MLP on the unit image feature alone."""
        super().__init__()
        layers, prev = [], d
        for h in hidden:
            layers += [nn.Linear(prev, h), nn.GELU(), nn.Dropout(dropout)]
            prev = h
        self.net = nn.Sequential(*layers, nn.Linear(prev, 1))
        self.scale = float(np.sqrt(d))  # unit vectors have ~1/sqrt(d) entries; bring to O(1)

    def forward(self, f_img, f_txt):
        """Reward per row, shape [n]; ``f_txt`` is accepted for the shared interface but ignored."""
        return self.net(F.normalize(f_img.float(), dim=-1) * self.scale).squeeze(-1)


def geometry(head, imgs, txts, n=20000, seed=0):
    """H statistics for one head on ``n`` anchors; returns (mean-grad share, top-1 share, cos with shuffled prompts) and H's eigenvectors."""
    idx = torch.randperm(len(imgs), generator=torch.Generator().manual_seed(seed))[:n]
    g = reward_gradients(head, imgs[idx], txts[idx]).double()
    H = preference_matrix(g)
    m = g.mean(0)
    perm = torch.randperm(len(idx), generator=torch.Generator().manual_seed(seed + 1))
    g2 = reward_gradients(head, imgs[idx], txts[idx][perm]).double()
    evals, evecs = eig_desc(H)
    return {"mean_grad_share": float(m @ m / H.trace()), "top1_share": float(evals[0] / evals.sum()),
            "cos_shuffled_prompt": float(F.cosine_similarity(g, g2).mean())}, evecs


def subset(split, n, seed):
    """Random ``n`` pairs of a split tuple (f_a, f_b, f_text, y), seeded."""
    idx = torch.randperm(len(split[3]), generator=torch.Generator().manual_seed(seed))[:n]
    return tuple(t[idx] for t in split)


def main() -> None:
    """Run tests A, B and C and write results.json / results.md."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--features", default=PILOT_FEATURES, help="CLIP-L features (default: the 30k pilot subset)")
    ap.add_argument("--out", default="outputs/structure")
    args = ap.parse_args()
    require(resolve(args.features) / "image_features.npz", hint="run scripts/make_feature_subset.py first")
    cfg = load_config()
    rc = dict(cfg["reward"])
    out = resolve(args.out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    splits, dim, _ = load_split_tensors(resolve(args.features))
    fa, fb, ft, _ = splits["train"]
    imgs, txts = torch.cat([fa, fb]), torch.cat([ft, ft])
    quiet = lambda s: None  # noqa: E731
    res: dict = {}

    def fit(model, sp=splits, seed=0):
        """Train ``model`` on splits ``sp`` with ``seed``; returns (model, test accuracy)."""
        set_seed(seed)
        m, info = train_head(model, sp, rc, seed, log=quiet)
        return m, evaluate(m, splits["test"], n_boot=0)["accuracy"]

    # A. prompt dependence
    full_acc, img_acc, shuf_acc = [], [], []
    heads = []
    for s in SEEDS:
        set_seed(s)
        m, a = fit(build_head("mlp", dim, hidden=[512, 256]), seed=s)
        heads.append(m)
        full_acc.append(a)
        f_a, f_b, f_t, y = splits["test"]
        perm = torch.randperm(len(y), generator=torch.Generator().manual_seed(s))
        shuf_acc.append(evaluate(m, (f_a, f_b, f_t[perm], y), n_boot=0)["accuracy"])
        set_seed(s)
        img_acc.append(fit(ImageOnly(dim), seed=s)[1])
    res["A"] = {"prompt_aware": full_acc, "image_only": img_acc, "prompt_aware_shuffled_prompts": shuf_acc}
    print(f"A  prompt-aware {np.mean(full_acc):.3f}  image-only {np.mean(img_acc):.3f}  "
          f"shuffled-prompt eval {np.mean(shuf_acc):.3f}  ({time.time() - t0:.0f}s)", flush=True)

    # B. learning curve
    res["B"] = {}
    for n in (3000, 6000, 12000, len(splits["train"][3])):
        accs, geo = [], []
        for s in SEEDS:
            sp = dict(splits, train=subset(splits["train"], n, s))
            set_seed(s)
            m, a = fit(build_head("mlp", dim, hidden=[512, 256]), sp=sp, seed=s)
            accs.append(a)
            geo.append(geometry(m, imgs, txts)[0])
        res["B"][n] = {"test_acc": accs, **{k: float(np.mean([g[k] for g in geo])) for k in geo[0]}}
        r = res["B"][n]
        print(f"B  n={n:6d}  acc {np.mean(accs):.3f}  mean-grad share {r['mean_grad_share']:.3f}  "
              f"cos(shuffled prompt) {r['cos_shuffled_prompt']:.3f}  ({time.time() - t0:.0f}s)", flush=True)

    # C. beyond the global direction (H from the seed-0 prompt-aware judge)
    geo0, U = geometry(heads[0], imgs, txts)
    U = U.float()
    u1 = U[:, :1]
    pca = pca_basis(F.normalize(imgs, dim=-1), 64)

    def proj_acc(basis):
        return [fit(ProjectedReward(basis), seed=s)[1] for s in SEEDS]

    res["C"] = {"geometry_of_H": geo0, "by_k": {}}
    for k in (1, 4, 8, 16, 32):
        row = {"top_k": proj_acc(U[:, :k]), "dirs_2_to_k+1": proj_acc(U[:, 1:k + 1]),
               "pca_k": proj_acc(pca[:, :k]), "random_k": [fit(ProjectedReward(random_basis(dim, k, s)), seed=s)[1] for s in SEEDS]}
        res["C"]["by_k"][k] = row
        print(f"C  k={k:2d}  top-k {np.mean(row['top_k']):.3f}  dirs 2..k+1 {np.mean(row['dirs_2_to_k+1']):.3f}  "
              f"pca {np.mean(row['pca_k']):.3f}  random {np.mean(row['random_k']):.3f}  ({time.time() - t0:.0f}s)", flush=True)
    P = torch.eye(dim) - u1 @ u1.T  # project out u1, keep the other 767 dims
    res["C"]["full_minus_u1"] = proj_acc(P)
    res["C"]["full"] = proj_acc(torch.eye(dim))  # identity basis = all dims, same head
    print(f"C  full {np.mean(res['C']['full']):.3f}  full minus u1 {np.mean(res['C']['full_minus_u1']):.3f}", flush=True)

    (out / "results.json").write_text(json.dumps(res, indent=2))

    def ms(x):
        return f"{np.mean(x):.3f} ± {np.std(x):.3f}"

    L = ["## A. Does the prompt matter? (test accuracy, 3 seeds)", "",
         "| judge | test accuracy |", "|---|---:|",
         f"| prompt-aware MLP | {ms(full_acc)} |", f"| image-only MLP (never sees the prompt) | {ms(img_acc)} |",
         f"| prompt-aware MLP, evaluated with shuffled prompts | {ms(shuf_acc)} |", "",
         "## B. Learning curve", "", "| train pairs | test acc | mean-gradient share of H | cos(grad, grad w/ shuffled prompt) |",
         "|---:|---:|---:|---:|"]
    for n, r in res["B"].items():
        L.append(f"| {n:,} | {ms(r['test_acc'])} | {r['mean_grad_share']:.3f} | {r['cos_shuffled_prompt']:.3f} |")
    L += ["", "## C. Is there signal beyond the global direction u1? (test accuracy, 3 seeds)", "",
          "| k | top-k (incl. u1) | directions 2..k+1 (u1 removed) | PCA-k | random-k |", "|---:|---:|---:|---:|---:|"]
    for k, r in res["C"]["by_k"].items():
        L.append(f"| {k} | {ms(r['top_k'])} | {ms(r['dirs_2_to_k+1'])} | {ms(r['pca_k'])} | {ms(r['random_k'])} |")
    L += ["", f"Full 768-dim: {ms(res['C']['full'])}. All 767 dims except u1: {ms(res['C']['full_minus_u1'])}.",
          f"\nTotal time {time.time() - t0:.0f}s."]
    (out / "results.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
