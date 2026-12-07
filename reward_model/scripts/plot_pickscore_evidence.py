"""Two figures for the PickScore follow-up, plotted from saved results (no recompute).

    uv run python scripts/plot_pickscore_evidence.py [--results outputs] [--figs reports/figs]

Reads <results>/pickscore/results.json, <results>/pickscore_coords/results.json,
<results>/discriminative/results.json and <figs>/explain_numbers.json. Writes:
  <figs>/pickscore_one_direction.{png,pdf}  weight on the top direction vs. its ranking accuracy
  <figs>/pickscore_acc_vs_k.png             PickScore accuracy kept inside its top-k H directions
                                            (skipped if discriminative/results.json is missing)

Error bars / bands: 95% binomial interval with n = 318 Pick-a-Pic validation_unique pairs
(every accuracy here is measured on those same 318 pairs; the k curve averages 5 random
2-fold splits of them, so 318 is the effective sample size, not 1,590).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "reports/figs"
N = 318

SURFACE, INK, INK2, MUTED, GRID = "#ffffff", "#0b0b0b", "#52514e", "#8a8984", "#e6e5e1"
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"


def ci95(p: float, n: int = N) -> float:
    """Half-width of the 95% normal-approximation binomial interval for accuracy ``p`` on ``n`` pairs."""
    return 1.96 * np.sqrt(p * (1 - p) / n)


def style(ax) -> None:
    """Apply the shared minimal axis style (no top/right spines, light y grid)."""
    ax.set_facecolor(SURFACE)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(MUTED)
    ax.tick_params(colors=INK2, labelsize=10)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)


def bar(ax, x, h, color, w, err=None) -> None:
    """Draw bars in the shared style, with optional error bars."""
    ax.bar(x, h, w, color=color, edgecolor=SURFACE, linewidth=2, yerr=err,
           error_kw={"ecolor": INK2, "elinewidth": 1.2, "capsize": 3})


def fig_one_direction(ps: dict, coords: dict, ours_share: float) -> None:
    """Figure: share of tr H on the top direction (A) and full vs. top-direction-only accuracy (B)."""
    p, c, o = ps["pickscore"], ps["clip_h"], ps["ours_clip_l"]
    vu = coords["populations"]["val_unique"]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(9.5, 3.7), facecolor=SURFACE,
                                 gridspec_kw={"width_ratios": [1.25, 1], "wspace": 0.3})

    # Panel A: how much of tr H the top direction holds. PickScore is shown in both coordinate
    # systems (normalized 1024-d embedding, 1280-d pre-projection features); same color, hatched.
    names = ["Our MLP judge\n(CLIP-L)", "PickScore\nembedding", "PickScore\npre-projection",
             "CLIP-H\nzero-shot"]
    shares = [ours_share, vu["ours_1024_unit"]["top1_share"], vu["pipeline_1280_preproj"]["top1_share"],
              c["image_H"]["top1_share"]]
    colors = [BLUE, ORANGE, ORANGE, MUTED]
    style(a1)
    for i, (s_, col) in enumerate(zip(shares, colors)):
        a1.bar(i, 100 * s_, 0.62, color=col, edgecolor=SURFACE, linewidth=1.5, hatch="///" if i == 2 else None)
        a1.text(i, 100 * s_ + 2, f"{100 * s_:.0f}%", ha="center", color=INK, fontsize=10, fontweight="bold")
    a1.set_xticks(np.arange(4), names, fontsize=9)
    a1.set_ylim(0, 110)
    a1.set_ylabel("share of tr H on the top direction (%)", color=INK2, fontsize=10)
    a1.set_title("A. Weight on the top direction of H", loc="left", fontsize=11, color=INK)

    # Panel B: accuracy of the full judge vs. ranking by the top direction alone (embedding coords)
    full = [o["mlp_medium"], p["acc_full"]]
    top = [o["u1_ruler"], p["acc_image_H_u1_ruler"]]
    x, w = np.arange(2), 0.36
    style(a2)
    bar(a2, x - w / 2, [100 * v for v in full], BLUE, w, [100 * ci95(v) for v in full])
    bar(a2, x + w / 2, [100 * v for v in top], AQUA, w, [100 * ci95(v) for v in top])
    for xi, v in zip(np.r_[x - w / 2, x + w / 2], full + top):
        a2.text(xi, 100 * v + 100 * ci95(v) + 0.8, f"{100 * v:.1f}%", ha="center", color=INK, fontsize=9)
    a2.axhline(50, color=MUTED, ls=":", lw=1.2)
    a2.set_xticks(x, ["Our MLP judge", "PickScore"], fontsize=9.5)
    a2.set_ylim(45, 88)
    a2.set_ylabel("accuracy vs. human labels (%)", color=INK2, fontsize=10)
    a2.set_title("B. Accuracy from the top direction alone", loc="left", fontsize=11, color=INK)
    from matplotlib.patches import Patch
    a2.legend(handles=[Patch(color=BLUE, label="full judge"), Patch(color=AQUA, label="top direction alone")],
              frameon=False, fontsize=9, loc="upper left", ncol=2, labelcolor=INK2)

    for ext in ("png", "pdf"):
        fig.savefig(FIG / f"pickscore_one_direction.{ext}", dpi=200, bbox_inches="tight", facecolor=SURFACE)
    plt.close(fig)


def fig_acc_vs_k(ds: dict) -> None:
    """Figure: PickScore accuracy when the score gap is restricted to its top-k H directions."""
    p = ds["pickscore"]
    ks = sorted(int(k) for k in p["by_basis"]["H"])
    acc = np.array([p["by_basis"]["H"][str(k)]["aware_human"] for k in ks])
    full = p["full_acc"]
    band = np.array([ci95(a) for a in acc])

    fig, ax = plt.subplots(figsize=(7.6, 4.6), facecolor=SURFACE)
    style(ax)
    ax.set_xscale("log", base=2)
    ax.fill_between(ks, 100 * (acc - band), 100 * (acc + band), color=BLUE, alpha=0.15, lw=0)
    ax.plot(ks, 100 * acc, color=BLUE, lw=2, marker="o", ms=8, mec=SURFACE, mew=2, zorder=3)
    ax.axhline(100 * full, color=INK2, ls="--", lw=1.2)
    ax.text(ks[0], 100 * full + 0.6, f"full PickScore {100 * full:.1f}%", color=INK2, fontsize=9.5)
    ax.axhline(50, color=MUTED, ls=":", lw=1.2)
    ax.text(ks[0], 50.6, "chance", color=MUTED, fontsize=9)

    i64 = ks.index(64)
    kept = (acc[i64] - 0.5) / (full - 0.5)  # share of above-chance accuracy retained
    ax.annotate(f"k = 64: {100 * acc[i64]:.1f}%\n≈{100 * kept:.0f}% of above-chance accuracy kept",
                xy=(64, 100 * acc[i64]), xytext=(9, 69.5), fontsize=9.5, color=INK,
                arrowprops={"arrowstyle": "-", "color": MUTED, "lw": 1})
    ax.set_xticks(ks, [str(k) for k in ks])
    ax.set_ylim(48, 78)
    ax.set_xlabel("k (top directions of PickScore's H kept)", color=INK2)
    ax.set_ylabel("accuracy vs. human labels (%)", color=INK2)
    ax.set_title("PickScore accuracy using only its top-k preference directions", loc="left",
                 fontsize=11.5, color=INK)
    fig.text(0.01, -0.05,
             "Score gap computed inside span(top-k eigenvectors of H); H fitted on unlabeled pairs + half the eval set, "
             "tested on the other half (5 random 2-fold splits).\n"
             "Shaded = 95% binomial interval, n = 318 pairs. PickScore itself is not retrained per k.",
             fontsize=8.5, color=MUTED)
    fig.savefig(FIG / "pickscore_acc_vs_k.png", dpi=170, bbox_inches="tight", facecolor=SURFACE)
    plt.close(fig)


def require_inputs(*paths: Path) -> None:
    """Exit with a readable message if a results file this figure is plotted from is missing."""
    missing = [str(p) for p in paths if not p.exists()]
    if missing:
        raise SystemExit("error: missing " + ", ".join(missing) + "\n  -> run the experiment scripts first "
                         "(README, 'Reproducing the paper').")


def main() -> None:
    """Load the saved results and write the figures (the k curve only if its results exist)."""
    global FIG
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", type=Path, default=ROOT / "outputs", help="folder holding the saved results")
    ap.add_argument("--figs", type=Path, default=FIG, help="where to write the figures")
    args = ap.parse_args()
    FIG = args.figs
    require_inputs(args.results / "pickscore/results.json", args.results / "pickscore_coords/results.json",
                   FIG / "explain_numbers.json")
    FIG.mkdir(parents=True, exist_ok=True)
    ps = json.loads((args.results / "pickscore/results.json").read_text())
    coords = json.loads((args.results / "pickscore_coords/results.json").read_text())
    ours_share = json.loads((FIG / "explain_numbers.json").read_text())["top1_share"]
    fig_one_direction(ps, coords, ours_share)
    print("wrote", FIG / "pickscore_one_direction.{png,pdf}")
    disc = args.results / "discriminative/results.json"
    if disc.exists():
        fig_acc_vs_k(json.loads(disc.read_text()))
        print("wrote", FIG / "pickscore_acc_vs_k.png")
    else:
        print("skipped pickscore_acc_vs_k.png:", disc, "not found")


if __name__ == "__main__":
    main()
