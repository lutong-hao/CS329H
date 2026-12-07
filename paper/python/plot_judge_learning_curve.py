"""Draw Figure 1 from a judge_scaling.py run or the published three-seed display values."""
import argparse
import csv
import json
from pathlib import Path
from statistics import mean, pstdev

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

EVIDENCE = Path(__file__).resolve().parents[1] / "evidence/reward_models"
HEADS = {"linear": ("Linear", "o", "#16718b"), "mlp_medium": ("MLP", "s", "#ae5a28"),
         "bilinear_r64": ("Bilinear (rank 64)", "^", "#31946d")}


def from_training(results):
    """Compute mean test accuracy and population SD across the three training seeds."""
    data = json.loads(results.read_text())
    rows = []
    for run in data["runs"].values():
        scores = [100 * seed["test_acc"] for seed in run["seeds"]]
        if len(scores) != 3:
            raise ValueError("Figure 1 needs three seeds for every head and training size")
        rows.append((run["head"], run["n_train"], mean(scores), pstdev(scores)))
    return rows, 100 * data["clip_score"]["test_acc"]


def main():
    """Plot six training sizes per head and the untrained CLIP-L baseline."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, help="Use a fresh judge_scaling/results.json")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.results:
        rows, baseline = from_training(args.results)
    else:
        with (EVIDENCE / "judge_scaling_display.csv").open(newline="") as stream:
            rows = [(r["head"], int(r["training_pairs"]), float(r["test_accuracy_percent"]),
                     float(r["three_seed_sd_pp"])) for r in csv.DictReader(stream)]
        baseline = 62.3
    fig, ax = plt.subplots(figsize=(4.2, 3.3), layout="constrained")
    for head, (label, marker, color) in HEADS.items():
        points = sorted((n, m, sd) for h, n, m, sd in rows if h == head)
        if len({n for n, _, _ in points}) != 6:
            parser.error(f"Expected the full six-size grid for {head}")
        n, m, _ = zip(*points)
        ax.fill_between(n, [m - sd for _, m, sd in points], [m + sd for _, m, sd in points],
                        color=color, alpha=0.16, linewidth=0)
        ax.plot(n, m, marker=marker, color=color, label=label)
    ax.set_xscale("log", base=2)
    ticks = sorted({n for _, n, _, _ in rows})
    ax.set_xticks(ticks, [f"{round(n / 1000)}k" for n in ticks])
    ax.axhline(baseline, color="0.45", linestyle="--", linewidth=1)
    ax.text(ticks[0], baseline + 0.1, f"CLIP similarity ({baseline:.1f}%)", fontsize=8)
    ax.set(xlabel="Training pairs", ylabel="Test accuracy (%)", ylim=(61, 68))
    ax.legend(frameon=False, fontsize=8)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=250)
    plt.close(fig)


if __name__ == "__main__":
    main()
