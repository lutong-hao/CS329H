"""Figures for the README, from saved results only (no recompute).

    uv run --project reward_model python analysis/pickscore_geometry/plot.py

figs/pickscore_geometry.png   A: what ranks pairs (shared direction vs prompt-specific)
                              B: accuracy kept inside the top-k directions of each basis
figs/transport_metrics.png    A: rank of local H_c by anchor set
                              B: where each metric's descent direction points
                              C: matching-signal size vs k (cost is divided by k)
Error bars: 95% binomial intervals with n = 318 validation pairs.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
FIGS = HERE / "figs"

SURFACE, INK, INK2, MUTED, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#8a8984", "#e6e5e1"
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
N = 318


def ci(p, n=N):
    """Half-width of the 95% normal-approximation binomial interval."""
    return 1.96 * np.sqrt(p * (1 - p) / n)


def style(ax, grid="y"):
    """Shared minimal axis style."""
    ax.set_facecolor(SURFACE)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(MUTED)
    ax.tick_params(colors=INK2, labelsize=9.5)
    ax.grid(axis=grid, color=GRID, lw=0.8)
    ax.set_axisbelow(True)


def title(ax, text):
    """Left-aligned panel title."""
    ax.set_title(text, loc="left", fontsize=10.5, color=INK)


def label_bars(ax, xs, vals, fmt, pad):
    """Write a value label above each bar."""
    for x, v in zip(xs, vals):
        ax.text(x, v + pad, fmt(v), ha="center", va="bottom", fontsize=9, color=INK)


def fig_geometry(output_dir=FIGS):
    """figs/pickscore_geometry.png from results/geometry.json."""
    r = json.loads((RESULTS / "geometry.json").read_text())
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12.5, 4.6), facecolor=SURFACE,
                                 gridspec_kw={"width_ratios": [1, 1.1], "wspace": 0.3})
    names = ["full", "prompt-\nspecific\nonly", "shared\ndirection\nonly", "top H\ndirection\nonly",
             "shuffled\nprompt"]
    vals = [r["acc_full"], r["acc_prompt_specific_only"], r["acc_shared_direction_only"],
            r["acc_image_H_u1_ruler"], r["acc_shuffled_prompt"]]
    colors = [BLUE, BLUE, ORANGE, ORANGE, MUTED]
    style(a1)
    x = np.arange(len(vals))
    a1.bar(x, [100 * v for v in vals], 0.62, color=colors, edgecolor=SURFACE, linewidth=2,
           yerr=[100 * ci(v) for v in vals], error_kw={"ecolor": INK2, "elinewidth": 1.1, "capsize": 3})
    for xi, v in zip(x, vals):
        a1.text(xi, 100 * (v + ci(v)) + 0.6, f"{100 * v:.1f}%", ha="center", fontsize=9, color=INK)
    a1.axhline(50, color=MUTED, ls=":", lw=1.1)
    a1.text(-0.45, 50.5, "chance", color=MUTED, fontsize=8.5, ha="left")
    a1.set_xticks(x, names, fontsize=8.8)
    a1.set_ylim(45, 82)
    a1.set_ylabel("agreement with human label (%)", color=INK2)
    share = r["image_H"]["top1_share"]
    title(a1, f"A. H's top direction holds {100 * share:.0f}% of the gradient energy,\n"
              "but the ranking comes from the prompt-specific part")

    sa = r["subspace_accuracy"]
    ks = sorted(int(k) for k in sa["by_basis"]["H"])
    style(a2)
    a2.set_xscale("log", base=2)
    series = (("H", "H (used by distillation)", BLUE), ("PCA", "PCA of pair differences", ORANGE),
              ("GAP", "gap-weighted", AQUA))
    for key, lab, col in series:
        acc = np.array([sa["by_basis"][key][str(k)]["aware_human"] for k in ks])
        a2.plot(ks, 100 * acc, color=col, lw=2, marker="o", ms=7, mec=SURFACE, mew=1.5, label=lab, zorder=3)
    full = sa["full_acc"]
    a2.axhline(100 * full, color=INK2, ls="--", lw=1.1)
    a2.text(ks[0], 100 * full + 0.5, f"full PickScore {100 * full:.1f}%", color=INK2, fontsize=8.8)
    a2.axhline(50, color=MUTED, ls=":", lw=1.1)
    a2.set_xticks(ks, [str(k) for k in ks])
    a2.set_xlim(ks[0] * 0.8, ks[-1] * 1.25)
    a2.set_ylim(48, 78)
    a2.set_xlabel("k (directions kept)", color=INK2)
    a2.set_ylabel("accuracy inside top-k directions (%)", color=INK2)
    a2.legend(frameon=False, fontsize=8.8, loc="lower right", labelcolor=INK2)
    title(a2, "B. Inside its top-64 H directions PickScore keeps\n"
              f"{100 * sa['by_basis']['H']['64']['aware_human']:.1f}% (full {100 * full:.1f}%)")
    fig.text(0.01, -0.05, "Pick-a-Pic v2 validation_unique, 318 non-tie pairs; bars = 95% binomial interval. "
             "B averages 5 random 2-fold splits (fit half / test half).", fontsize=8.3, color=MUTED)
    fig.savefig(output_dir / "pickscore_geometry.png", dpi=170, bbox_inches="tight", facecolor=SURFACE)
    plt.close(fig)


def fig_metrics(output_dir=FIGS):
    """figs/transport_metrics.png from results/transport_metrics.json."""
    r = json.loads((RESULTS / "transport_metrics.json").read_text())
    fig, (a1, a2, a3) = plt.subplots(1, 3, figsize=(15, 4.6), facecolor=SURFACE,
                                     gridspec_kw={"wspace": 0.32, "width_ratios": [1, 1.25, 1]})
    b = r["B_local_metric_rank"]
    names = ["2 teacher\n(current)", "4 teacher\n+4 student", "64\nrandom", "global H\n(all prompts)"]
    vals = [b["teacher_2"]["median"], b["balanced_4_4"]["median"], b["random_64"]["median"],
            r["global_H"]["top1_share"]]
    style(a1)
    x = np.arange(4)
    a1.bar(x, [100 * v for v in vals], 0.62, color=[ORANGE, ORANGE, ORANGE, BLUE], edgecolor=SURFACE, linewidth=2)
    for xi, v in zip(x, vals):
        a1.text(xi, 100 * v + 1.5, f"{100 * v:.2f}%" if v > 0.99 else f"{100 * v:.0f}%", ha="center", fontsize=9, color=INK)
    a1.set_xticks(x, names, fontsize=8.6)
    a1.set_xlabel("anchors used for per-prompt H_c", color=INK2)
    a1.set_ylim(0, 112)
    a1.set_ylabel("share of trace on top eigenvalue (%)", color=INK2)
    title(a1, "A. Per-prompt H_c is rank 1\nwhatever the anchors")

    c = r["C_metrics_by_k"]["64"]
    kinds = ["local", "mix", "global", "subspace"]
    lab = {"local": "local H_c\n(current)", "mix": "mix 0.5", "global": "global", "subspace": "isotropic\non U_64"}
    up = [c[k]["median_cos_descent_vs_reward_grad"] for k in kinds]
    tt = [c[k]["median_cos_descent_vs_to_teacher"] for k in kinds]
    style(a2)
    x, w = np.arange(4), 0.36
    a2.bar(x - w / 2, up, w, color=BLUE, edgecolor=SURFACE, linewidth=2, label="uphill on PickScore")
    a2.bar(x + w / 2, tt, w, color=AQUA, edgecolor=SURFACE, linewidth=2, label="toward teacher images")
    for xi, v in zip(np.r_[x - w / 2, x + w / 2], up + tt):
        a2.text(xi, v + 0.02, f"{v:.2f}", ha="center", fontsize=8.8, color=INK)
    a2.set_xticks(x, [lab[k] for k in kinds], fontsize=8.8)
    a2.set_ylim(0, 1.08)
    a2.set_ylabel("cosine with transport descent direction", color=INK2)
    a2.legend(frameon=False, fontsize=8.8, loc="upper right", labelcolor=INK2)
    title(a2, "B. Local/global metrics push score up;\nonly isotropic pulls images toward the teacher")

    ks = [16, 64, 128]
    style(a3)
    for kind, col in (("local", ORANGE), ("subspace", AQUA)):
        g = [r["C_metrics_by_k"][str(k)][kind]["median_feature_grad_norm"] for k in ks]
        a3.plot(ks, g, color=col, lw=2, marker="o", ms=7, mec=SURFACE, mew=1.5, label=lab[kind].replace("\n", " "))
        a3.text(ks[-1] * 1.08, g[-1], f"{g[-1]:.2g}", color=INK2, fontsize=8.8, va="center")
    a3.set_xscale("log", base=2)
    a3.set_yscale("log")
    a3.set_xticks(ks, [str(k) for k in ks])
    a3.set_xlim(12, 190)
    a3.set_xlabel("k", color=INK2)
    a3.set_ylabel("transport feature-gradient norm", color=INK2)
    a3.legend(frameon=False, fontsize=8.8, loc="lower left", labelcolor=INK2)
    title(a3, "C. The /k normalization shrinks the\nmatching signal as k grows")
    fig.text(0.01, -0.05, f"{r['n_test_prompts']} held-out prompts x 4 SDXL / 4 SD1.5 images, unit PickScore embeddings; "
             "repository Transport (debiased Sinkhorn, eps 0.05); medians over prompts.", fontsize=8.3, color=MUTED)
    fig.savefig(output_dir / "transport_metrics.png", dpi=170, bbox_inches="tight", facecolor=SURFACE)
    plt.close(fig)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output-dir", type=Path, default=FIGS, help="Directory for the two figures")
    output_dir = parser.parse_args().output_dir
    missing = [str(RESULTS / f) for f in ("geometry.json", "transport_metrics.json") if not (RESULTS / f).exists()]
    if missing:
        sys.exit("error: missing " + ", ".join(missing) + "\n  -> run geometry.py and transport_metrics.py first")
    output_dir.mkdir(parents=True, exist_ok=True)
    fig_geometry(output_dir)
    fig_metrics(output_dir)
    print("wrote", *sorted(p.name for p in output_dir.glob("*.png")))
