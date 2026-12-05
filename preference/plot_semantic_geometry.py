"""Plot a semantic-geometry report without conflating sensitivity and preference."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main():
    p = argparse.ArgumentParser()
    p.add_argument("report", type=Path)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    report = json.loads(args.report.read_text())
    rows = sorted(report["concepts"], key=lambda c: c["isotropic_enrichment"], reverse=True)
    names = [r["concept"].replace("_", " ") for r in rows]
    y = np.arange(len(rows))
    fig, axes = plt.subplots(1, 3, figsize=(12.8, 6.5), sharey=True,
                             gridspec_kw={"width_ratios": [1.05, 1, 1]})
    color = "#326d9c"
    enrichment = [r["isotropic_enrichment"] for r in rows]
    axes[0].barh(y, enrichment, color=color, height=.58)
    axes[0].axvline(1, color="#8b949e", ls="--", lw=1)
    axes[0].set_xlabel("I(a) / [trace(H) / dimension]")
    axes[0].set_title("Sensitivity enrichment", loc="left", fontweight="bold")
    axes[0].set_yticks(y, names)
    signed = np.array([r["signed_derivative"] for r in rows])
    cis = np.array([r["signed_derivative_prompt_bootstrap_95"] for r in rows])
    axes[1].hlines(y, cis[:, 0], cis[:, 1], color=color, lw=2)
    axes[1].scatter(signed, y, color=color, s=28, zorder=3)
    axes[1].axvline(0, color="#8b949e", lw=1)
    axes[1].set_xlabel("Mean derivative\nPrompt bootstrap 95% CI")
    axes[1].set_title("Signed local derivative", loc="left", fontweight="bold")
    med = np.array([r["split_half_cosine_median"] for r in rows])
    low = np.array([r["split_half_cosine_05"] for r in rows])
    axes[2].hlines(y, low, med, color="#bb7535", lw=3)
    axes[2].scatter(med, y, color="#bb7535", s=28, zorder=3)
    axes[2].set_xlim(min(0., float(low.min())-.05), 1.02)
    axes[2].set_xlabel("Split-half cosine\n5th percentile to median")
    axes[2].set_title("Wording stability", loc="left", fontweight="bold")
    axes[0].invert_yaxis()
    for ax in axes:
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.tick_params(axis="y", length=0)
        ax.grid(axis="x", alpha=.16)
        ax.set_axisbelow(True)
    control = bool(report.get("control"))
    fig.suptitle("PickScore semantic pilot — prompt-only control" if control else "Semantic geometry pilot",
                 x=.03, ha="left", y=.97, fontsize=17, fontweight="bold")
    subtitle = f'{report["anchor_prompts"]} prompts · {len(rows)} concepts · {report["pairs_per_concept"]} description pairs per concept'
    if control:
        subtitle += " · No images evaluated"
    fig.text(.03, .91, subtitle, fontsize=10, color="#505a64")
    fig.text(.03, .035,
             "Sensitivity is unsigned. Positive describes the chosen axis orientation, not necessarily better quality.\n"
             "This control does not explain the trained attention geometry or establish a teacher advantage.",
             fontsize=9, color="#505a64")
    fig.subplots_adjust(left=.19, right=.98, top=.81, bottom=.19, wspace=.30)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output.with_suffix(".png"), dpi=180, facecolor="white")
    fig.savefig(args.output.with_suffix(".pdf"), facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    main()
