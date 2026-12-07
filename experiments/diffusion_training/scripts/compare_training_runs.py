"""Reproduce the archived 100-versus-1,000-update comparison on CPU.

Requires NumPy, Matplotlib, and Pillow; no models or network access. This is a
specific archived comparison, not a general experiment comparison utility.
"""
import argparse
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
NAMES = ["generated-pilot-lr1e-5-pres1e-2", "generated-pilot-lr1e-5-pres1e-2-u1000"]
STEPS = [100, 1000]
LABELS = ["100 updates", "1,000 updates"]
COLORS = ["#2467A6", "#CC641F"]
REPLICATES = 20000
SEED = 329


def read_json(path):
    return json.loads(path.read_text())


def read_lines(path):
    return [json.loads(s) for s in path.read_text().splitlines() if s.strip()]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-root", type=Path,
                        default=REPO_ROOT / "results" / "training-artifacts",
                        help="Directory containing the two archived run folders")
    parser.add_argument("--output", type=Path,
                        default=REPO_ROOT / "output" / "review-reproduced" / "comparison",
                        help="New or empty directory for reproduced JSON and figures")
    args = parser.parse_args()
    ROOT = args.results_root.resolve()
    DEST = args.output.resolve()
    if DEST.is_relative_to(ROOT) or DEST.is_relative_to(REPO_ROOT / "results"):
        parser.error("Output must be outside the source results directories")
    if DEST.exists() and (not DEST.is_dir() or any(DEST.iterdir())):
        parser.error("Refusing to overwrite a nonempty destination; choose a new --output")
    DEST.mkdir(parents=True, exist_ok=True)

    runs = [ROOT / n for n in NAMES]
    configs = [read_json(p / "train-config.json") for p in runs]
    evaluations = [read_lines(p / "evaluation.jsonl") for p in runs]
    training = [read_lines(p / "train.jsonl") for p in runs]
    summaries = [read_json(p / "summary.json") for p in runs]
    probes = [read_json(p / "diagnostics" / f"probe-checkpoint-{step:06d}" / "report.json")
              for p, step in zip(runs, STEPS)]
    indexed = [{r["prompt_id"]: r for r in records} for records in evaluations]
    assert all(len(i) == len(e) for i, e in zip(indexed, evaluations)), "Duplicate prompt IDs"
    ids = sorted(indexed[0])
    assert ids == sorted(indexed[1]) and len(ids) == 50
    assert all(p["status"] == "complete" for p in probes)
    assert probes[0]["geometry_sha256"] == probes[1]["geometry_sha256"]
    assert summaries[0]["geometry"] == summaries[1]["geometry"]
    config_diffs = {k: [configs[0].get(k), configs[1].get(k)]
                    for k in set(configs[0]) | set(configs[1])
                    if configs[0].get(k) != configs[1].get(k)}
    assert "updates" in config_diffs and set(config_diffs) <= {"updates", "output", "prompts"}
    for pid in ids:
        a, b = [e[pid] for e in indexed]
        for key in ("original_pickscore", "original_transport", "teacher_pickscore"):
            assert a[key] == b[key], (pid, key)
        sa, sb = [{s["seed"]: s for s in r["samples"]} for r in (a, b)]
        assert set(sa) == set(sb) and len(sa) == 2
        assert all(sa[s]["original_pickscore"] == sb[s]["original_pickscore"] for s in sa)

    bootstrap = np.random.default_rng(SEED).integers(0, len(ids), (REPLICATES, len(ids)))


    def stats(values):
        x = np.asarray(values, dtype=np.float64)
        assert np.isfinite(x).all()
        return {"mean": float(x.mean()),
                "ci95": np.quantile(x[bootstrap].mean(axis=1), [.025, .975]).tolist()}


    keys = ["pickscore_gain", "pickscore_win_fraction", "transport_improvement",
            "preservation_squared", "projected_drift_squared"]
    metrics = {}
    for key in keys:
        a, b = [np.array([e[pid][key] for pid in ids], dtype=np.float64) for e in indexed]
        delta = b - a
        metrics[key] = {"100": stats(a), "1000": stats(b),
                        "difference_1000_minus_100": stats(delta),
                        "prompts_increased": int((delta > 0).sum()),
                        "prompts_decreased": int((delta < 0).sum()),
                        "prompts_tied": int((delta == 0).sum())}
        for value, summary in zip((a, b), summaries):
            assert np.isclose(value.mean(), summary["evaluation"]["metrics"][key]["mean"],
                              rtol=0, atol=1e-9)

    probe_summaries = []
    for probe in probes:
        recs = probe["records"]
        assert all(r["replay_features"]["max_abs"] == 0 for r in recs)
        assert all(r["replay_features"]["relative_l2"] == 0 for r in recs)
        assert all(r["parameter_gradients"]["raw_preservation_norm"] == 0
                   for r in recs if r["phase"] == "zero_lora")
        probe_summaries.append({"checkpoint_step": probe["checkpoint_step"],
            "all_replays_exact": True, "zero_adapter_preservation_gradient_zero": True,
            "checkpoint_records": [{"prompt_id": r["prompt_id"], **r["parameter_gradients"]}
                                   for r in recs if r["phase"] == "checkpoint"]})

    train_summaries = []
    for records, cfg in zip(training, configs):
        assert [r["step"] for r in records] == list(range(1, cfg["updates"] + 1))
        blocks = []
        for offset in range(0, len(records), 100):
            block = records[offset:offset + 100]
            blocks.append({"first_step": block[0]["step"], "last_step": block[-1]["step"],
                **{k: float(np.mean([r[k] for r in block]))
                   for k in ("transport", "preservation", "pickscore_gain", "grad_norm")}})
        train_summaries.append({"updates": len(records),
            "unique_prompts": len({pid for r in records for pid in r["prompt_ids"]}),
            "clipped_fraction": float(np.mean([r["grad_norm"] > cfg["max_grad_norm"] for r in records])),
            "blocks_of_100_updates": blocks})

    source_hashes = {}
    for p, step in zip(runs, STEPS):
        for rel in ("evaluation.jsonl", "summary.json", "train.jsonl", "train-config.json",
                    f"diagnostics/probe-checkpoint-{step:06d}/report.json"):
            source_hashes[str((p / rel).relative_to(ROOT))] = hashlib.sha256((p / rel).read_bytes()).hexdigest()

    report = {
        "runs": {str(s): n for s, n in zip(STEPS, NAMES)},
        "pairing": {"prompts": len(ids), "samples_per_prompt": 2,
            "identical_sample_seeds_and_original_scores": True,
            "identical_original_transport_and_teacher_scores": True,
            "identical_geometry": True, "geometry_sha256": probes[0]["geometry_sha256"],
            "configuration_differences": {
                key: values if key == "updates" else [f"<{name}>/{key}" for name in NAMES]
                for key, values in config_diffs.items()},
            "same_first_100_training_prompt_ids": all(a["prompt_ids"] == b["prompt_ids"]
                                                      for a, b in zip(*training)),
            "identical_first_100_training_losses": all(a["loss"] == b["loss"]
                                                       for a, b in zip(*training))},
        "inference": {"method": "Paired percentile bootstrap of prompt-level means",
            "replicates": REPLICATES, "random_seed": SEED,
            "unit": "Prompt (two image samples kept together)",
            "scope": "Conditional on these two trained adapters; exploratory development-set analysis",
            "limitations": ["No correction for multiple metrics or prior development-set reuse.",
                "Does not estimate variation over training seeds.",
                "The runs were trained separately; their first 100 numerical trajectories differ.",
                "PickScore is an automatic reward, not independent human preference.",
                "Training blocks use different prompts/noise and cannot establish convergence or overfitting.",
                "Probe findings cover four fixed training prompts only.",
                "Previews show only the first saved sample of four prompts."]},
        "metrics": metrics, "probes": probe_summaries, "training": train_summaries,
        "per_prompt": [{"prompt_id": pid,
            **{key + "_difference": indexed[1][pid][key] - indexed[0][pid][key] for key in keys}}
            for pid in ids], "source_sha256": source_hashes}
    (DEST / "paired-comparison.json").write_text(json.dumps(report, indent=2) + "\n")

    plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.6))
    for ax, key, title, ylabel in zip(axes[:2], ["pickscore_gain", "preservation_squared"],
            ["No clear reward difference", "More drift in the 1,000-update run"],
            ["PickScore gain over original SD1.5", "Mean squared feature drift (sum)"]):
        for i, step in enumerate(STEPS):
            st = metrics[key][str(step)]
            mean = st["mean"]
            lo, hi = st["ci95"]
            ax.errorbar(i, mean, yerr=[[mean - lo], [hi - mean]], fmt="o", color=COLORS[i],
                        capsize=6, markersize=9, linewidth=2)
        ax.set_xticks([0, 1], LABELS)
        ax.set_xlim(-.5, 1.5)
        ax.axhline(0, color="0.55", linewidth=.8, linestyle="--")
        ax.set_ylabel(ylabel)
        ax.set_title(title, fontsize=11)
        ax.grid(axis="y", alpha=.2)
        delta = metrics[key]["difference_1000_minus_100"]
        lo, hi = delta["ci95"]
        ax.text(.5, -.22, f"Paired change: {delta['mean']:+.4f}\n95% CI [{lo:+.4f}, {hi:+.4f}]",
                transform=ax.transAxes, ha="center", va="top", fontsize=10)
    ax = axes[2]
    for i, probe in enumerate(probe_summaries):
        recs = probe["checkpoint_records"]
        x = np.arange(len(recs)) + (i - .5) * .15
        y = [r["weighted_preservation_to_transport_ratio"] for r in recs]
        ax.plot(x, y, "o", color=COLORS[i], markersize=8, label=LABELS[i])
    ax.axhline(1, color="0.55", linestyle="--", linewidth=1)
    ax.set_xticks(np.arange(4), [str(r["prompt_id"]) for r in recs])
    ax.set_xlabel("Fixed training prompt ID")
    ax.set_ylabel("Preservation / transport gradient norm")
    ax.set_title("Weighted gradient balance varies by prompt", fontsize=11)
    ax.set_ylim(0, 7.1)
    ax.legend(frameon=False, loc="center right")
    ax.grid(axis="y", alpha=.2)
    fig.suptitle("100 vs 1,000 updates · learning rate 1e−5 · preservation weight 0.01", y=1.01)
    fig.text(.5, -.075, "Evaluation: 50 paired prompts × 2 identical seeds; 20,000 prompt-bootstrap replicates.\n"
             "Separately trained adapters; intervals omit training-seed variation. Probes cover four training prompts only.",
             ha="center", fontsize=9, color="0.35")
    fig.tight_layout(w_pad=2)
    fig.savefig(DEST / "comparison.png", dpi=170, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    # Scientific contact sheet: show unmodified experimental images with labels.
    fig, axes = plt.subplots(4, 3, figsize=(9, 12.3))
    descriptions = ["500 · Two rock singers, comic book style", "501 · Cricket mutant in a glass jar",
                    "502 · Chess figure and flash symbol", "503 · Animated-film-style sunset"]
    for row, pid in enumerate(ids[:4]):
        for col in range(3):
            runidx = 0 if col < 2 else 1
            variant = "original" if col == 0 else "adapted"
            path = runs[runidx] / "preview" / f"{pid:04d}-{variant}.png"
            if col == 0:
                other = runs[1] / "preview" / path.name
                assert path.read_bytes() == other.read_bytes()
            ax = axes[row, col]
            ax.imshow(Image.open(path), interpolation="nearest")
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_visible(False)
            sample = indexed[runidx][pid]["samples"][0]
            score = sample[f"{variant}_pickscore"]
            ax.set_xlabel(f"PickScore {score:.3f}", fontsize=10)
            if row == 0:
                ax.set_title(["Original SD1.5", "100 updates", "1,000 updates"][col], pad=10)
        axes[row, 0].set_ylabel(descriptions[row], fontsize=9, rotation=0, ha="left", va="bottom")
        axes[row, 0].yaxis.set_label_coords(0, 1.01 if row else 1.12)
    fig.suptitle("Same prompt and noise · saved evaluation previews", fontsize=15, y=1.01)
    fig.text(.5, -.007, "First saved image from each of four prompts; illustrative, not a representative quality benchmark.\n"
             "Captions abbreviate the original prompts. PickScore labels apply to individual displayed images.",
             ha="center", fontsize=9, color="0.35")
    fig.tight_layout(h_pad=2.4, w_pad=.8)
    fig.savefig(DEST / "preview-comparison.png", dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(json.dumps({"pairing": report["pairing"], "metrics": metrics,
                      "artifacts": [n for n in ("paired-comparison.json", "comparison.png", "preview-comparison.png")]}, indent=2))


if __name__ == "__main__":
    main()
