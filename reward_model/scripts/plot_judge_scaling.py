"""Report figure for the reward-model section, plotted from saved results (no recompute).

    uv run python scripts/plot_judge_scaling.py

Reads outputs/judge_scaling/results.json (scripts/judge_scaling.py) and
outputs/pickscore/results.json (scripts/pickscore_geometry.py). Writes
reports/figs/judge_scaling.png and .pdf:
  A. test accuracy vs. number of training pairs for three frozen-CLIP-L heads (mean ± sd, 3 seeds)
  B. accuracy on the 318 official validation_unique pairs: zero-shot CLIP, our judges, PickScore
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
SURFACE, INK, INK2, MUTED, GRID = "#ffffff", "#0b0b0b", "#52514e", "#8a8984", "#e6e5e1"
HEADS = {"linear": ("Linear", "#2a78d6", "o"), "mlp_medium": ("MLP", "#eb6834", "s"),
         "bilinear_r64": ("Bilinear (rank 64)", "#1baf7a", "^")}


def require_inputs(*paths: Path) -> None:
    """Exit with a readable message if a results file this figure is plotted from is missing."""
    missing = [str(p) for p in paths if not p.exists()]
    if missing:
        raise SystemExit("error: missing " + ", ".join(missing) + "\n  -> run the experiment scripts first "
                         "(README, 'Reproducing the paper').")


def style(ax) -> None:
    """Apply the shared minimal axis style (no top/right spines, light y grid)."""
    ax.set_facecolor(SURFACE)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(MUTED)
    ax.tick_params(colors=INK2, labelsize=9)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)


def main() -> None:
    """Draw panels A and B from the saved results and save PNG + PDF."""
    argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter).parse_args()
    require_inputs(ROOT / "outputs/judge_scaling/results.json", ROOT / "outputs/pickscore/results.json")
    FIG.mkdir(parents=True, exist_ok=True)
    js = json.loads((ROOT / "outputs/judge_scaling/results.json").read_text())
    ps = json.loads((ROOT / "outputs/pickscore/results.json").read_text())
    n_vu = js["n_val_unique"]
    fig, (a, b) = plt.subplots(1, 2, figsize=(10, 3.8), facecolor=SURFACE,
                               gridspec_kw={"width_ratios": [1.25, 1], "wspace": 0.3})

    # A. learning curves on the 10k-pair test set
    style(a)
    a.set_xscale("log", base=2)
    ends = []
    for head, (label, color, marker) in HEADS.items():
        runs = sorted((r for r in js["runs"].values() if r["head"] == head), key=lambda r: r["n_train"])
        if not runs:
            continue
        n = np.array([r["n_train"] for r in runs])
        m = np.array([100 * np.mean([s["test_acc"] for s in r["seeds"]]) for r in runs])
        sd = np.array([100 * np.std([s["test_acc"] for s in r["seeds"]]) for r in runs])
        a.fill_between(n, m - sd, m + sd, color=color, alpha=0.15, lw=0)
        a.plot(n, m, color=color, lw=2, marker=marker, ms=7, mec=SURFACE, mew=1.5, zorder=3)
        ends.append([m[-1], label, n[-1]])
    ends.sort()  # direct labels at the right end, pushed apart so they never overlap
    for i in range(1, len(ends)):
        ends[i][0] = max(ends[i][0], ends[i - 1][0] + 0.28)
    for y, label, x in ends:
        a.text(x * 1.12, y, label, color=INK, fontsize=9, va="center")
    clip = 100 * js["clip_score"]["test_acc"]
    a.axhline(clip, color=MUTED, ls=":", lw=1.2)
    ns = sorted({r["n_train"] for r in js["runs"].values()})
    a.text(ns[-1] * 1.12, clip + 0.15, "CLIP similarity\n(no training)", color=INK2, fontsize=8.5, va="bottom")
    a.set_xticks(ns, [f"{round(n / 1000)}k" for n in ns])
    a.set_xlim(ns[0] / 1.3, ns[-1] * 3.2)
    a.set_xlabel("training pairs (Pick-a-Pic v2)", color=INK2)
    a.set_ylabel(f"test accuracy (%), n = {js['n_test']:,}", color=INK2)
    a.set_title("A. Frozen CLIP-L judges: more data helps slowly", loc="left", fontsize=10.5, color=INK)

    # B. the same 318 pairs PickScore was scored on
    style(b)
    best = max((r for r in js["runs"].values() if r["n_train"] == ns[-1]),
               key=lambda r: np.mean([s["val_unique_acc"] for s in r["seeds"]]))
    rows = [("CLIP-H\nzero-shot", ps["clip_h"]["acc_full"], MUTED),
            ("CLIP-L\nsimilarity", js["clip_score"]["val_unique_acc"], MUTED),
            (f"Ours, best\n({round(ns[-1] / 1000)}k pairs)",
             np.mean([s["val_unique_acc"] for s in best["seeds"]]), HEADS[best["head"]][1]),
            ("PickScore\n(fine-tuned\nCLIP-H)", ps["pickscore"]["acc_full"], INK2)]
    x = np.arange(len(rows))
    for xi, (_label, v, color) in zip(x, rows):
        ci = 1.96 * np.sqrt(v * (1 - v) / n_vu)  # 95% normal-approximation binomial interval
        b.bar(xi, 100 * v, 0.62, color=color, edgecolor=SURFACE, linewidth=2, yerr=100 * ci,
              error_kw={"ecolor": INK2, "elinewidth": 1.1, "capsize": 3})
        b.text(xi, 100 * (v + ci) + 0.8, f"{100 * v:.1f}", ha="center", color=INK, fontsize=9.5)
    b.axhline(50, color=MUTED, ls=":", lw=1.2)
    b.text(0.5, 50.6, "chance", color=INK2, fontsize=8.5, ha="center", va="bottom", zorder=4)  # gap between bars 1-2
    b.set_xticks(x, [r[0] for r in rows], fontsize=8.5)
    b.set_ylim(40, 82)
    b.set_ylabel(f"accuracy (%), n = {n_vu} pairs", color=INK2)
    b.set_title("B. Gap to PickScore on identical pairs", loc="left", fontsize=10.5, color=INK)

    fig.text(0.01, -0.06,
             "A: mean ± sd over 3 seeds; test pairs share no prompts with training. "
             "B: Pick-a-Pic v2 validation_unique non-tie pairs; bars = 95% binomial interval.",
             fontsize=8, color=MUTED)
    for ext in ("png", "pdf"):
        fig.savefig(FIG / f"judge_scaling.{ext}", dpi=200, bbox_inches="tight", facecolor=SURFACE)
    plt.close(fig)
    print("wrote", FIG / "judge_scaling.png")


if __name__ == "__main__":
    main()
