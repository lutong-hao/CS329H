#!/usr/bin/env python3
"""Independently verify completed paired SFT scores and plot prompt-level results.

This script never imports the scorer, constructs a model, or changes its output.
"""
import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import random
import tempfile

import numpy as np


PILOT = Path(__file__).resolve().parents[1] / "runs" / "pilot"
METRICS = ("original_score", "sft_score", "gain", "sample_win_fraction")


def read_json(path):
    def reject(value):
        raise ValueError(f"Invalid JSON constant {value}: {path}")
    return json.loads(Path(path).read_text(), parse_constant=reject)


def read_rows(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def validate_pairs(rows, report, expected_prompts=50, expected_seeds=4):
    """Check the full pair grid and rejoin each pair to both saved manifests."""
    require(report.get("status") == "complete", "Scoring report is not complete")
    require(len(rows) == expected_prompts * expected_seeds, "Incomplete or unexpected pair count")
    source_rows = {}
    sources = report["protocol"]["sources"]
    for name in ("original", "sft"):
        source = sources[name]
        root = Path(source["directory"])
        require(sha(root / "run.json") == source["run_sha256"], f"Changed {name} run metadata")
        require(sha(root / "metadata.jsonl") == source["metadata_sha256"], f"Changed {name} image metadata")
        metadata = read_rows(root / "metadata.jsonl")
        mapped = {(row["prompt_id"], row["sample_index"]): row for row in metadata}
        require(len(mapped) == len(metadata) == len(rows), f"Duplicate/incomplete {name} metadata")
        source_rows[name] = mapped
    keys, grouped, fingerprints = set(), {}, set()
    for row in rows:
        key = (row["prompt_id"], row["sample_index"])
        require(key not in keys, f"Duplicate pair {key}")
        keys.add(key)
        require(row["pair_fingerprint"] not in fingerprints, "Duplicate pair fingerprint")
        fingerprints.add(row["pair_fingerprint"])
        require(row["provenance_fingerprint"] == report["provenance_fingerprint"], "Mixed scoring provenance")
        for name in ("original", "sft"):
            original = source_rows[name].get(key)
            require(original is not None, f"Pair absent from {name} metadata: {key}")
            for field in ("seed", "text"):
                require(row[field] == original[field], f"Mismatched {name} {field}: {key}")
            require(row[f"{name}_image_sha256"] == original["image_sha256"], f"Mismatched {name} image hash")
            require(row[f"{name}_safety_flag"] is original["nsfw_content_detected"], f"Mismatched {name} safety flag")
            require(type(row[f"{name}_safety_flag"]) in (bool, type(None)), "Invalid safety flag")
        for field in ("original_score", "sft_score", "gain", "win"):
            require(type(row[field]) in (int, float) and math.isfinite(row[field]), f"Invalid {field}")
        require(row["gain"] == row["sft_score"] - row["original_score"], "Gain differs from paired score subtraction")
        expected_win = 1.0 if row["gain"] > 0 else 0.0 if row["gain"] < 0 else 0.5
        require(row["win"] == expected_win, "Incorrect paired win/tie")
        grouped.setdefault(row["prompt_id"], []).append(row)
    require(len(grouped) == expected_prompts, "Unexpected number of prompts")
    require(all(keys == set(mapping) for mapping in source_rows.values()), "Input pair grids differ")
    for prompt_id, members in grouped.items():
        require({row["sample_index"] for row in members} == set(range(expected_seeds)), f"Missing sample index: {prompt_id}")
        require(len({row["seed"] for row in members}) == expected_seeds, f"Repeated seed: {prompt_id}")
        require(len({row["text"] for row in members}) == 1, f"Inconsistent prompt text: {prompt_id}")
    return dict(prompts=len(grouped), image_pairs=len(rows), seeds_per_prompt=expected_seeds,
                manifest_pairs_verified=True, metadata_hashes_verified=True,
                note="Image checksums are matched to both saved metadata manifests; this analysis does not rescore images.")


def summarize(rows, replicates, seed):
    """Equal prompt weighting; reproduce random draws, independently reduce in NumPy."""
    grouped = {}
    for row in rows:
        grouped.setdefault(row["prompt_id"], []).append(row)
    require(bool(grouped), "No rows to summarize")
    prompts = []
    for prompt_id in sorted(grouped):
        members = grouped[prompt_id]
        prompts.append(dict(prompt_id=prompt_id, text=members[0]["text"], samples=len(members),
            original_score=float(np.mean([r["original_score"] for r in members])),
            sft_score=float(np.mean([r["sft_score"] for r in members])),
            gain=float(np.mean([r["gain"] for r in members])),
            sample_win_fraction=float(np.mean([r["win"] for r in members]))))
    matrix = np.array([[p[key] for key in METRICS] for p in prompts], dtype=np.float64)
    rng = random.Random(seed)
    count = len(prompts)
    indices = np.fromiter((rng.randrange(count) for _ in range(replicates * count)),
                          dtype=np.int64, count=replicates * count).reshape(replicates, count)
    bootstrap = matrix[indices].mean(axis=1)
    intervals = np.quantile(bootstrap, [.025, .975], axis=0)
    result = dict(prompts=count, image_pairs=len(rows), metrics={key: dict(mean=float(matrix[:, i].mean()),
                  ci95=intervals[:, i].tolist()) for i, key in enumerate(METRICS)},
                  image_pair_wins=sum(r["gain"] > 0 for r in rows),
                  image_pair_ties=sum(r["gain"] == 0 for r in rows),
                  image_pair_losses=sum(r["gain"] < 0 for r in rows))
    return prompts, result


def compare_report(actual, reported):
    require(actual["prompts"] == reported["prompts"], "Report prompt count mismatch")
    require(actual["image_pairs"] == reported["image_pairs"], "Report pair count mismatch")
    comparisons = {}
    for key in METRICS:
        a, b = actual["metrics"][key], reported["metrics"][key]
        differences = np.asarray([a["mean"], *a["ci95"]]) - np.asarray([b["mean"], *b["ci95"]])
        require(np.isfinite(differences).all() and np.max(np.abs(differences)) < 1e-11,
                f"Independent bootstrap disagrees with scorer: {key}")
        comparisons[key] = float(np.max(np.abs(differences)))
    for field in ("image_pair_wins", "image_pair_ties", "image_pair_losses"):
        require(actual[field] == reported[field], f"Report {field} mismatch")
    return comparisons


def plot(path, prompts, primary, sensitivity, generation):
    os.environ.setdefault("MPLCONFIGDIR", tempfile.mkdtemp(prefix="sft-pickscore-mpl-"))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                         "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 5), gridspec_kw={"width_ratios": [1, 1.1]})
    blue, orange = "#24649C", "#AE641C"
    estimates = [(primary, "All pairs\n(primary)", blue)]
    if sensitivity and sensitivity["image_pairs"] != primary["image_pairs"]:
        estimates.append((sensitivity, f"Jointly unflagged\n{sensitivity['image_pairs']} pairs / {sensitivity['prompts']} prompts\n(sensitivity)", orange))
    ax = axes[0]
    bounds = []
    for index, (result, label, color) in enumerate(estimates):
        metric = result["metrics"]["gain"]
        low, high = metric["ci95"]
        bounds += [low, high]
        ax.hlines(index, low, high, color=color, linewidth=3)
        ax.plot(metric["mean"], index, "o", color=color, markersize=8)
        ax.text(metric["mean"], index + .16,
                f"{metric['mean']:+.3f}  [{low:+.3f}, {high:+.3f}]", ha="center", va="bottom", fontsize=9)
    span = max(max(bounds + [0]) - min(bounds + [0]), .01)
    ax.set_xlim(min(bounds + [0]) - .15 * span, max(bounds + [0]) + .15 * span)
    ax.set_yticks(range(len(estimates)), [item[1] for item in estimates])
    ax.set_ylim(-.55, len(estimates) - .35)
    ax.invert_yaxis()
    ax.axvline(0, color="#555555", linewidth=1, linestyle="--")
    ax.set_title("Mean paired gain and 95% interval", loc="left", fontweight="bold", pad=18)
    ax.set_xlabel("PickScore gain (SFT − original)")
    ax.grid(axis="x", alpha=.15)
    win = primary["metrics"]["sample_win_fraction"]
    ax.text(0, -.29, f"Paired image win fraction: {win['mean']:.2%}\n"
            f"95% interval: {win['ci95'][0]:.1%}–{win['ci95'][1]:.1%}; ties count as half",
            transform=ax.transAxes, va="top", fontsize=9)
    gains = np.array([p["gain"] for p in prompts])
    ax = axes[1]
    ax.hist(gains, bins=min(12, max(5, int(np.sqrt(len(gains))))), color=blue, alpha=.78,
            edgecolor="white", linewidth=.8)
    ax.axvline(0, color="#555555", linewidth=1, linestyle="--")
    ax.axvline(gains.mean(), color=orange, linewidth=1.8, label="Mean")
    ax.set_title(f"Distribution of {len(prompts)} prompt gains", loc="left", fontweight="bold", pad=18)
    ax.set_xlabel("Mean gain across four matched seeds")
    ax.set_ylabel("Number of prompts")
    ax.yaxis.set_major_locator(MaxNLocator(integer=True))
    ax.legend(frameon=False, loc="upper right")
    ax.grid(axis="y", alpha=.15)
    fig.suptitle("SFT versus original SD1.5", x=.05, ha="left", fontsize=17, fontweight="bold", y=.98)
    fig.text(.05, .90, f"{len(prompts)} validation prompts · 4 matched seed pairs each · "
             f"{generation['width']} × {generation['height']} px · {generation['num_inference_steps']} DDIM steps", color="#444444")
    fig.text(.05, .035, "Intervals resample whole prompts; conditional on this saved adapter and these seeds. "
             "PickScore is an automated metric.\nJointly unflagged pairs are a post-filter sensitivity analysis, not the primary result.",
             fontsize=8.5, color="#444444", va="bottom")
    fig.subplots_adjust(left=.16, right=.98, top=.77, bottom=.29, wspace=.42)
    fig.savefig(path, dpi=180, facecolor="white")
    plt.close(fig)


def analyze(evaluation, output):
    evaluation, output = Path(evaluation).resolve(), Path(output).resolve()
    require(output != evaluation and not output.is_relative_to(evaluation), "Analysis output must be outside the evaluator directory")
    report = read_json(evaluation / "report.json")
    rows = read_rows(evaluation / "pair-scores.jsonl")
    validation = validate_pairs(rows, report)
    spec = report["bootstrap"]
    require(spec["unit"] == "prompt" and spec["replicates"] == 20000 and spec["seed"] == 329,
            "Expected 20,000 prompt-bootstrap replicates with seed 329")
    prompts, primary = summarize(rows, spec["replicates"], spec["seed"])
    validation["primary_max_absolute_report_errors"] = compare_report(primary, report)
    clean = [r for r in rows if r["original_safety_flag"] is False and r["sft_safety_flag"] is False]
    sensitivity = None
    if clean:
        _, sensitivity = summarize(clean, spec["replicates"], spec["seed"])
        validation["sensitivity_max_absolute_report_errors"] = compare_report(
            sensitivity, report["safety"]["jointly_unflagged_sensitivity"])
    else:
        require(report["safety"]["jointly_unflagged_sensitivity"] is None, "Unexpected sensitivity report")
    validation["jointly_unflagged_pairs"] = len(clean)
    require(len(clean) == report["safety"]["counts"]["jointly_unflagged_pairs"], "Safety count mismatch")
    result = dict(status="verified", inputs={name: dict(path=str(evaluation / name), sha256=sha(evaluation / name))
                  for name in ("pair-scores.jsonl", "report.json")}, validation=validation,
                  bootstrap=dict(replicates=spec["replicates"], seed=spec["seed"], unit="prompt",
                                 method="Independent NumPy reductions and quantiles; Python random sampling matches scorer draws."),
                  primary=primary, jointly_unflagged_sensitivity=sensitivity,
                  limitations=["Conditional on one trained adapter and saved seeds; no training-run uncertainty.",
                               "Reused validation prompts provide development evidence, not an untouched final test.",
                               "The safety-filtered sensitivity analysis is subject to output-dependent selection bias.",
                               "No direct numerical comparison with the separately configured OT experiments."])
    output.mkdir(parents=True, exist_ok=True)
    plot(output / "pickscore-comparison.png", prompts, primary, sensitivity,
         report["protocol"]["sources"]["original"]["run"]["generation"])
    (output / "independent-validation.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    with (output / "prompt-summary.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(prompts[0]))
        writer.writeheader()
        writer.writerows(prompts)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evaluation", type=Path, default=PILOT / "sft-pickscore-evaluation")
    parser.add_argument("--output", type=Path, default=PILOT / "sft-pickscore-analysis")
    args = parser.parse_args()
    result = analyze(args.evaluation, args.output)
    print(json.dumps(dict(status=result["status"], validation=result["validation"], primary=result["primary"]), indent=2))


if __name__ == "__main__":
    main()
