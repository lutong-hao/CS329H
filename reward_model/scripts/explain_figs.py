"""Explainer figures for the preference geometry (no training; ~1 min on a laptop).

    uv run python scripts/explain_figs.py

Uses the MLP-medium judge (outputs/reward), its H eigenvectors on proxy anchors
(outputs/subspace_mlp/geometry.npz), cached Pick-a-Pic test features and the local
mini anchor bank images. Writes reports/figs/explain_*.png and explain_numbers.json.

1. explain_spectrum.png   share of H per eigendirection (why "one direction")
2. explain_pair_diffs.png (winner - loser) along H directions 1-5 vs PCA 1-5, test pairs
3. explain_prompt.png     judge score with the true prompt vs a shuffled prompt
4. explain_dir_images.png anchor images with the lowest / highest position on u1..u5
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from PIL import Image  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from spot.geometry.subspace import pca_basis, reward_gradients  # noqa: E402
from spot.reward.model import build_head  # noqa: E402
from spot.reward.train import load_split_tensors  # noqa: E402
from spot.utils.config import PILOT_FEATURES, REPO_ROOT, require, resolve  # noqa: E402

BLUE, ORANGE, GRAY, INK, INK2 = "#2a78d6", "#eb6834", "#a3a29c", "#0b0b0b", "#52514e"
FIG = REPO_ROOT / "reports/figs"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": GRAY, "axes.labelcolor": INK2, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": "#e6e5e0", "grid.linewidth": 0.6, "axes.axisbelow": True})


def load_judge(reward_dir: Path):
    """Load the MLP-medium judge checkpoint from outputs/reward and return it in eval mode."""
    ck = torch.load(reward_dir / "mlp_medium.pt", weights_only=False)
    h = build_head(dim=ck["dim"], **ck["spec"])
    h.load_state_dict(ck["state_dict"])
    return h.eval()


def main() -> None:
    """Build the four explainer figures and write the headline numbers to explain_numbers.json."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--features", default=PILOT_FEATURES, help="CLIP-L features (default: the 30k pilot subset)")
    ap.add_argument("--reward-dir", default="outputs/reward", help="heads from train_reward.py")
    ap.add_argument("--geometry", default="outputs/subspace_mlp/geometry.npz", help="from subspace_analysis.py")
    ap.add_argument("--anchors", default="data/anchors", help="anchor bank (generate_anchor_bank.py + anchor_analysis.py)")
    ap.add_argument("--out", default="reports/figs")
    args = ap.parse_args()
    anchors = resolve(args.anchors)
    require(resolve(args.features) / "image_features.npz", hint="run scripts/make_feature_subset.py first")
    require(resolve(args.reward_dir) / "mlp_medium.pt", hint="run scripts/train_reward.py first")
    require(args.geometry, hint="run scripts/subspace_analysis.py --head mlp_medium --out outputs/subspace_mlp first")
    require(anchors / "anchor_features.npz", hint="run scripts/generate_anchor_bank.py and scripts/anchor_analysis.py first")
    global FIG
    FIG = resolve(args.out)
    FIG.mkdir(parents=True, exist_ok=True)
    nums: dict = {}
    judge = load_judge(resolve(args.reward_dir))
    geo = np.load(resolve(args.geometry))
    ev = geo["eigenvalues"]
    U = torch.from_numpy(geo["U_top128"][:, :5]).float()
    splits, dim, _ = load_split_tensors(resolve(args.features))
    fa, fb, ft, y = splits["test"]
    tra, trb, trt, ytr = splits["train"]
    pca = pca_basis(F.normalize(torch.cat([tra, trb]), dim=-1), 5)

    # orient each direction so that "higher = more often the human pick" (sign of an eigenvector is arbitrary)
    def orient(B):
        """Flip each column of B (D, k) so the train winner is, on average, higher along it."""
        win = torch.where(ytr[:, None] > 0.5, F.normalize(tra, dim=-1), F.normalize(trb, dim=-1))
        lose = torch.where(ytr[:, None] > 0.5, F.normalize(trb, dim=-1), F.normalize(tra, dim=-1))
        s = torch.sign(((win - lose) @ B).mean(0))
        return B * s

    U, pca = orient(U), orient(pca)
    # mean gradient direction vs u1
    g = reward_gradients(judge, tra[:5000], trt[:5000])
    nums["cos_u1_mean_gradient"] = float(F.cosine_similarity(g.mean(0), U[:, 0], dim=0).abs())

    # ---- 1. spectrum
    share = ev / ev.sum()
    fig, ax = plt.subplots(figsize=(6.4, 3.2))
    n = 12
    ax.bar(np.arange(1, n + 1), share[:n] * 100, color=[BLUE] + [GRAY] * (n - 1), width=0.7)
    ax.set_xticks(np.arange(1, n + 1))
    ax.set_xlabel("eigendirection of H (sorted)")
    ax.set_ylabel("share of H (%)")
    ax.set_ylim(0, 105)
    ax.text(1, share[0] * 100 + 2, f"{share[0]:.1%}", ha="center", color=INK, fontsize=9)
    ax.text(2.3, 20, f"directions 2–768 together: {1 - share[0]:.1%}", color=INK2, fontsize=9)
    ax.set_title("How sensitive the judge is along each direction (MLP judge, 20k Pick-a-Pic images)",
                 fontsize=10, color=INK, loc="left")
    fig.tight_layout()
    fig.savefig(FIG / "explain_spectrum.png", dpi=160)
    plt.close(fig)
    nums["top1_share"], nums["top5_share"] = float(share[0]), float(share[:5].sum())

    # ---- 2. winner - loser along each direction (test pairs)
    va, vb = F.normalize(fa, dim=-1), F.normalize(fb, dim=-1)
    win = torch.where(y[:, None] > 0.5, va, vb)
    lose = torch.where(y[:, None] > 0.5, vb, va)
    d = win - lose
    fig, axes = plt.subplots(2, 5, figsize=(13, 5), sharey="row")
    nums["winner_higher"] = {}
    for row, (B, name, col) in enumerate([(U, "H direction", BLUE), (pca, "PCA direction", ORANGE)]):
        # scale by sqrt(D) so coordinates of unit-norm features are O(1) rather than ~1/sqrt(D)
        proj = (d @ B).numpy() * np.sqrt(dim)
        for i in range(5):
            ax = axes[row, i]
            x = proj[:, i]
            lim = np.percentile(np.abs(x), 99)
            ax.hist(x, bins=np.linspace(-lim, lim, 41), color=col, alpha=0.85, edgecolor="white", linewidth=0.4)
            ax.axvline(0, color=INK, linewidth=0.8)
            frac = float((x > 0).mean())
            nums["winner_higher"][f"{name} {i + 1}"] = frac
            ax.set_title(f"{name} {i + 1}\nwinner higher in {frac:.1%}", fontsize=9, color=INK)
            ax.set_yticks([])
            ax.grid(False)
            if row == 1:
                ax.set_xlabel("winner − loser (scaled)")
    fig.suptitle("Each test pair: position of the human-preferred image minus the rejected one, along one direction. "
                 "50% = the direction says nothing about preference.", fontsize=10, color=INK, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(FIG / "explain_pair_diffs.png", dpi=160)
    plt.close(fig)

    # ---- 3. prompt effect
    with torch.no_grad():
        r_true = judge(fa, ft).numpy()
        perm = torch.randperm(len(ft), generator=torch.Generator().manual_seed(0))
        r_shuf = judge(fa, ft[perm]).numpy()
        # every row gets the same mean prompt feature: a "no particular prompt" baseline
        r_null = judge(fa, torch.zeros_like(ft[:1]).expand_as(ft) + ft.mean(0)).numpy()
        d_true = r_true - judge(fb, ft).numpy()
        d_shuf = r_shuf - judge(fb, ft[perm]).numpy()
    nums["corr_true_vs_shuffled_prompt"] = float(np.corrcoef(r_true, r_shuf)[0, 1])
    nums["corr_true_vs_mean_prompt"] = float(np.corrcoef(r_true, r_null)[0, 1])
    nums["corr_pair_diff_true_vs_shuffled"] = float(np.corrcoef(d_true, d_shuf)[0, 1])
    nums["same_winner_true_vs_shuffled"] = float(((d_true > 0) == (d_shuf > 0)).mean())
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.3))
    for ax, (a, b, xl, yl, t) in zip(axes, [
            (r_true, r_shuf, "score of image A, its own prompt", "score of image A, a random prompt",
             f"Single image score: r = {nums['corr_true_vs_shuffled_prompt']:.2f}\n(prompt shifts the level)"),
            (d_true, d_shuf, "score(A) − score(B), own prompt", "score(A) − score(B), random prompt",
             f"Pair gap: r = {nums['corr_pair_diff_true_vs_shuffled']:.2f}, same winner "
             f"{nums['same_winner_true_vs_shuffled']:.0%}\n(the ranking barely changes)")]):
        ax.scatter(a, b, s=6, color=BLUE, alpha=0.35, linewidths=0)
        lo, hi = np.percentile(np.r_[a, b], [0.5, 99.5])
        ax.plot([lo, hi], [lo, hi], color=GRAY, linewidth=1)
        ax.set_xlim(lo, hi)
        ax.set_ylim(lo, hi)
        ax.set_xlabel(xl)
        ax.set_ylabel(yl)
        ax.set_title(t, fontsize=10, color=INK, loc="left")
    fig.tight_layout()
    fig.savefig(FIG / "explain_prompt.png", dpi=160)
    plt.close(fig)

    # ---- 4. anchor images along u1..u5
    an = np.load(anchors / "anchor_features.npz")
    meta = {m: json.loads((anchors / m / "meta.json").read_text()) for m in ("sdxl", "sd15")}
    files = [anchors / m / nm for m in ("sdxl", "sd15")
             for nm, x in sorted(meta[m].items()) if not x["black"]]  # same order as anchor_analysis.encode
    assert len(files) == len(an["model"])
    av = F.normalize(torch.from_numpy(an["f_img"].astype(np.float32)), dim=-1)
    with torch.no_grad():
        ar = judge(torch.from_numpy(an["f_img"].astype(np.float32)), torch.from_numpy(an["f_txt"].astype(np.float32))).numpy()
    ap = (av @ U).numpy()
    nums["anchor_corr_u1_vs_judge_score"] = float(np.corrcoef(ap[:, 0], ar)[0, 1])
    nums["anchor_u1_mean"] = {m: float(ap[an["model"] == m, 0].mean() * np.sqrt(dim)) for m in ("sdxl", "sd15")}
    m_per = 5
    fig, axes = plt.subplots(5, 2 * m_per + 1, figsize=(15, 7.6),
                             gridspec_kw={"width_ratios": [1] * m_per + [0.25] + [1] * m_per})
    for i in range(5):
        order = np.argsort(ap[:, i])
        picks = list(order[:m_per]) + [None] + list(order[-m_per:])
        for c, idx in enumerate(picks):
            ax = axes[i, c]
            ax.axis("off")
            if idx is None:
                ax.text(0.5, 0.5, "→", ha="center", va="center", fontsize=18, color=INK2, transform=ax.transAxes)
                continue
            img = Image.open(files[idx]).convert("RGB")
            img.thumbnail((160, 160))
            ax.imshow(img)
            ax.set_title(f"{an['model'][idx].upper()}  r={ar[idx]:.1f}", fontsize=7, color=INK2, pad=2)
        axes[i, 0].text(-0.15, 0.5, f"u{i + 1}", transform=axes[i, 0].transAxes, ha="right", va="center",
                        fontsize=12, color=INK)
    fig.suptitle("The 245 generated anchor images, sorted along each H direction: 5 lowest (left) → 5 highest (right). "
                 "r = judge score.", fontsize=10, color=INK, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(FIG / "explain_dir_images.png", dpi=130)
    plt.close(fig)

    (FIG / "explain_numbers.json").write_text(json.dumps(nums, indent=2))
    print(json.dumps(nums, indent=2))


if __name__ == "__main__":
    main()
