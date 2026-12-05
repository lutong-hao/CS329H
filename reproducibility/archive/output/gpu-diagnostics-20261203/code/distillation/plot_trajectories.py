"""Plot three integrity-verified checkpoint trajectories without running a GPU.

The horizontal axis is mean squared PickScore-feature displacement per feature,
not a measurement of artistic style. Confidence intervals resample prompts,
using the same draws for every metric, checkpoint and method.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

import numpy as np

from .integrity import digest
from .matched_evaluation import compare_records, read_rows
from .config import fingerprint


METHODS = {"pres001": "OT preservation 0.01", "pres0005": "OT preservation 0.005",
           "dpo": "Diffusion DPO"}
CONTRACT_KEYS = ("heldout_prompts", "samples_per_prompt", "generation", "numerical_policy_version",
                 "sampler", "noise_seed_namespace", "noise_generation", "vae_precision",
                 "transport_epsilon", "scorer", "preprocess", "evaluation_implementation")
FROZEN_FILES = ("data/comparisons.jsonl", "geometry.pt", "comparison-features.pt", "train-prompts.jsonl")
EVALUATION_FILES = ("evaluation.jsonl", "evaluation-report.json", "evaluation-contract.json", "status.json")
CHECKPOINT_FILES = ("pytorch_lora_weights.safetensors", "training-state.pt", "config.json")
PLOTTED_METRICS = ("pickscore_gain", "full_feature_drift_per_dimension",
                   "complement_feature_drift_per_dimension", "projected_feature_drift_per_dimension")


def read_json(path):
    return json.loads(Path(path).read_text())


class HashVerifier:
    """Hash large frozen inputs once, and reject mutations throughout plotting."""
    def __init__(self):
        self.cache = {}

    @staticmethod
    def stamp(path):
        s = path.stat()
        return s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns

    def check(self, path, expected):
        path = Path(path).resolve()
        before = self.stamp(path)
        if path in self.cache:
            saved_stamp, actual = self.cache[path]
            if before != saved_stamp:
                raise ValueError("A verified input changed during plotting")
        else:
            actual = digest(path)
            if self.stamp(path) != before:
                raise ValueError("An input changed while its hash was being read")
            self.cache[path] = before, actual
        if actual != expected:
            raise ValueError(f"Input hash mismatch: {path.name}")
        return actual

    def receipt(self, root, name, required):
        root = Path(root).resolve()
        receipt = read_json(root / name)
        if not set(required).issubset(receipt.get("sha256", {})):
            raise ValueError(f"Incomplete integrity receipt: {name}")
        for filename, expected in receipt["sha256"].items():
            target = (root / filename).resolve()
            if not target.is_relative_to(root):
                raise ValueError("Integrity receipt escapes its directory")
            self.check(target, expected)
        return receipt

    def unchanged(self):
        for path, (stamp, _) in self.cache.items():
            if self.stamp(path) != stamp:
                raise ValueError("A verified input changed during plotting")


def basis_information(path):
    import torch
    geometry = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    u = geometry.get("U")
    if (not isinstance(u, torch.Tensor) or u.ndim != 2 or not torch.isfinite(u).all()
            or not 0 < u.shape[1] < u.shape[0]):
        raise ValueError("Geometry needs a finite U with known feature dimension and nonempty complement")
    u = u.double()
    error = float((u.T @ u - torch.eye(u.shape[1], dtype=u.dtype)).abs().max())
    if error > 1e-4:
        raise ValueError("Geometry U is not orthonormal; drift components cannot be added")
    return {"feature_dimension": u.shape[0], "rank": u.shape[1],
            "basis_max_abs_orthogonality_error": error, "orthogonality_tolerance": 1e-4}


def finite_number(value, label, *, nonnegative=False):
    if (isinstance(value, bool) or not isinstance(value, (int, float))
            or not math.isfinite(value) or nonnegative and value < 0):
        raise ValueError(f"Expected finite {'nonnegative ' if nonnegative else ''}number: {label}")
    return float(value)


def prompt_metrics(rows, dimension, rank):
    """Recompute gain from paired sample scores; drift is already sample-averaged."""
    if not (type(dimension) is int and type(rank) is int and 0 < rank < dimension):
        raise ValueError("Missing or invalid geometry feature dimension/rank")
    values = {name: [] for name in PLOTTED_METRICS}
    for row in rows:
        samples = row["samples"]
        if not samples:
            raise ValueError("Empty evaluation sample list")
        gains = [finite_number(s["adapted_pickscore"], "adapted_pickscore")
                 - finite_number(s["original_pickscore"], "original_pickscore") for s in samples]
        gain = float(np.mean(gains))
        if not math.isclose(finite_number(row["pickscore_gain"], "pickscore_gain"), gain,
                            rel_tol=1e-5, abs_tol=1e-6):
            raise ValueError("Prompt gain differs from authoritative paired sample scores")
        outside = finite_number(row["preservation_squared"], "preservation_squared", nonnegative=True)
        inside = finite_number(row["projected_drift_squared"], "projected_drift_squared", nonnegative=True)
        values["pickscore_gain"].append(gain)
        values["full_feature_drift_per_dimension"].append((outside + inside) / dimension)
        values["complement_feature_drift_per_dimension"].append(outside / (dimension - rank))
        values["projected_feature_drift_per_dimension"].append(inside / rank)
    return {name: np.asarray(v, dtype=np.float64) for name, v in values.items()}


def bootstrap_summary(values, indices):
    array = np.asarray(values, dtype=np.float64)
    return {"mean": float(array.mean()),
            "ci95": np.quantile(array[indices].mean(axis=1), [.025, .975]).tolist()}


def verify_report(report, rows, values):
    # Reports made by experiment.evaluate use 2,000 draws and seed 329. Check
    # both means and intervals rather than publishing a stale summary.
    indices = np.random.default_rng(329).integers(0, len(rows), (2000, len(rows)))
    raw = {"pickscore_gain": values["pickscore_gain"],
           "preservation_squared": [r["preservation_squared"] for r in rows],
           "projected_drift_squared": [r["projected_drift_squared"] for r in rows]}
    for name, data in raw.items():
        expected = bootstrap_summary(data, indices)
        saved = report.get("metrics", {}).get(name, {})
        if (not math.isclose(finite_number(saved.get("mean"), name), expected["mean"],
                             rel_tol=1e-5, abs_tol=1e-6)
                or not isinstance(saved.get("ci95"), list) or len(saved["ci95"]) != 2
                or not np.allclose([finite_number(v, name) for v in saved["ci95"]], expected["ci95"],
                                   rtol=1e-5, atol=1e-6)):
            raise ValueError(f"Evaluation report differs from authoritative rows: {name}")


def source_identity(contract, verifier):
    source = Path(contract["source"]).resolve()
    hashes = contract["source_sha256"]
    for filename, expected in hashes.items():
        verifier.check(filename, expected)
    result = {}
    for name in FROZEN_FILES:
        expected = hashes.get(str(source / name))
        if expected is None:
            raise ValueError(f"Evaluation contract is missing frozen source hash: {name}")
        result[name] = expected
    verifier.receipt(source, "geometry-integrity.json", FROZEN_FILES[:3])
    return source, result


def verify_prompt_ids(rows, source_rows, contract):
    expected = [r["prompt_id"] for r in source_rows if r["split"] == "heldout"]
    if [r["prompt_id"] for r in rows] != expected:
        raise ValueError("Evaluation prompt IDs differ from the source held-out split")
    # Exact documented prepare.sample_seed algorithm, without importing model
    # loading libraries into a plotting command.
    for row in rows:
        for j, sample in enumerate(row["samples"]):
            key = f"{contract['generation']['seed']}:heldout-evaluation:{row['prompt_id']}:{j}".encode()
            seed = int.from_bytes(hashlib.sha256(key).digest()[:8], "little") % (2**63 - 1)
            if sample.get("seed") != seed:
                raise ValueError("Evaluation sample seed differs from the matched source protocol")


def load_trajectories(paths, *, replicates=2000, seed=329, baseline_tolerance=1e-3):
    if set(paths) != set(METHODS):
        raise ValueError("Supply exactly preservation 0.01, preservation 0.005, and DPO trajectories")
    if type(replicates) is not int or replicates < 100:
        raise ValueError("Use at least 100 bootstrap replicates")
    finite_number(baseline_tolerance, "baseline tolerance", nonnegative=True)
    verifier, reference_contract, reference_rows = HashVerifier(), None, None
    shared_hashes, basis, indices, source_rows = None, None, None, None
    points, training_configs = [], []
    for method in METHODS:
        root = Path(paths[method]).resolve()
        trajectory = read_json(root / "trajectory.json")
        if trajectory.get("status") != "complete" or not trajectory.get("evaluations"):
            raise ValueError("Trajectory must be complete with at least one sealed evaluation")
        last_step, method_config = 0, None
        for item in trajectory["evaluations"]:
            step = item.get("step")
            if type(step) is not int or step <= last_step:
                raise ValueError("Checkpoint steps must be positive, unique and increasing")
            last_step = step
            evaluation = (root / f"checkpoint-{step:06d}").resolve()
            if Path(item["output"]).resolve() != evaluation:
                raise ValueError("Trajectory evaluation path differs from its checkpoint step")
            verifier.receipt(evaluation, "evaluation-integrity.json", EVALUATION_FILES)
            if read_json(evaluation / "status.json").get("status") != "complete":
                raise ValueError("Checkpoint evaluation is not complete")
            contract = read_json(evaluation / "evaluation-contract.json")
            if not (contract.get("geometry_integrity_receipt_verified") is True
                    and contract.get("checkpoint_integrity_receipt_verified") is True):
                raise ValueError("Evaluation must have verified source and checkpoint receipts")
            for key in CONTRACT_KEYS:
                if key not in contract:
                    raise ValueError(f"Missing evaluation contract setting: {key}")
                if reference_contract is not None and contract[key] != reference_contract[key]:
                    raise ValueError(f"Evaluation contracts differ: {key}")
            source, frozen = source_identity(contract, verifier)
            if shared_hashes is not None and frozen != shared_hashes:
                raise ValueError("Training/evaluation data, geometry or feature bank differ")
            if shared_hashes is None:
                shared_hashes, reference_contract = frozen, contract
                basis = basis_information(source / "geometry.pt")
                source_rows = read_rows(source / "data/comparisons.jsonl")
                if (any(r["split"] not in ("train", "heldout") for r in source_rows)
                        or len({r["prompt_id"] for r in source_rows}) != len(source_rows)
                        or len({r["prompt_key"] for r in source_rows}) != len(source_rows)):
                    raise ValueError("Source contains duplicate prompts or invalid train/held-out splits")
            adapter = Path(contract["adapter"]).resolve()
            if (Path(item["checkpoint"]).resolve() != adapter or adapter.name != f"checkpoint-{step:06d}"):
                raise ValueError("Checkpoint identity differs from the trajectory step")
            receipt = verifier.receipt(adapter, "checkpoint-integrity.json", CHECKPOINT_FILES)
            if receipt.get("step") != step or receipt.get("geometry_sha256") != frozen["geometry.pt"]:
                raise ValueError("Checkpoint step or geometry hash differs")
            for filename in ("pytorch_lora_weights.safetensors", "config.json", "checkpoint-integrity.json"):
                if str(adapter / filename) not in contract["source_sha256"]:
                    raise ValueError("Evaluation contract omits a required checkpoint input")
            config = read_json(adapter / "config.json")
            for key in ("student_resolution", "student_model", "student_revision", "precision", "strict_numerics"):
                if config.get(key) != contract["generation"].get(key):
                    raise ValueError(f"Training and matched evaluation settings differ: {key}")
            if config.get("comparison_manifest_sha256") != frozen["data/comparisons.jsonl"]:
                raise ValueError("Checkpoint training data differs from the evaluation source")
            if method == "dpo":
                if contract.get("dpo_training_receipt_verified") is not True:
                    raise ValueError("DPO trajectory lacks its DPO training receipt")
                for path in (adapter / "dpo-checkpoint.json", adapter.parent / "dpo-config.json"):
                    if str(path) not in contract["source_sha256"]:
                        raise ValueError("Evaluation contract omits its DPO receipt/configuration")
                record = read_json(adapter.parent / "dpo-config.json")
                saved = read_json(adapter / "dpo-checkpoint.json")
                if (record.get("schema_version") != 3 or record.get("pairing_policy") != "bank_cover"
                        or record.get("preference_source") != "pickscore" or record.get("config") != config
                        or saved.get("step") != step or saved.get("training_fingerprint") != fingerprint(record)
                        or saved.get("adapter_sha256") != receipt["sha256"]["pytorch_lora_weights.safetensors"]
                        or saved.get("training_state_sha256") != receipt["sha256"]["training-state.pt"]):
                    raise ValueError("DPO must use verified PickScore-labelled bank-cover training")
                if any(record.get("source_files", {}).get(name) != expected for name, expected in frozen.items()):
                    raise ValueError("DPO training data or geometry differs from the shared source")
                train_rows = [r for r in source_rows if r["split"] == "train"]
                if (record.get("train_prompts") != len(train_rows)
                        or record.get("unique_training_images") != sum(len(r["images"]) for r in train_rows)):
                    raise ValueError("DPO training prompt/image coverage differs from the shared teacher bank")
            elif (contract.get("dpo_training_receipt_verified")
                  or config.get("preservation_weight") != {"pres001": .01, "pres0005": .005}[method]):
                raise ValueError("OT trajectory has the wrong method or preservation weight")
            if method_config is not None and config != method_config:
                raise ValueError("Training configuration changed across checkpoints")
            method_config = config
            report = read_json(evaluation / "evaluation-report.json")
            rows = read_rows(evaluation / "evaluation.jsonl")
            count, samples = contract["heldout_prompts"], contract["samples_per_prompt"]
            if (count < 2 or samples < 2 or len(rows) != count
                    or report.get("heldout_prompts") != count or report.get("samples_per_prompt") != samples
                    or any(len(r["samples"]) != samples for r in rows)):
                raise ValueError("Incorrect evaluation prompt/sample counts")
            if Path(report.get("checkpoint", "")).resolve() != adapter:
                raise ValueError("Evaluation report identifies a different checkpoint")
            if item.get("metrics") != report.get("metrics"):
                raise ValueError("Trajectory summary is stale relative to its sealed evaluation report")
            verify_prompt_ids(rows, source_rows, contract)
            if reference_rows is None:
                reference_rows = rows
                indices = np.random.default_rng(seed).integers(0, count, (replicates, count))
            pairing = compare_records(rows, reference_rows, baseline_tolerance)
            if not pairing["original_scores_within_tolerance"]:
                raise ValueError("Original baseline scores differ beyond tolerance")
            values = prompt_metrics(rows, basis["feature_dimension"], basis["rank"])
            verify_report(report, rows, values)
            points.append({"method": method, "label": METHODS[method], "step": step,
                           "metrics": {k: bootstrap_summary(v, indices) for k, v in values.items()},
                           "original_score_max_abs_difference": pairing["original_score_max_abs_difference"],
                           "evaluation_sha256": digest(evaluation / "evaluation.jsonl"),
                           "contract_sha256": digest(evaluation / "evaluation-contract.json"),
                           "checkpoint_sha256": receipt["sha256"]["pytorch_lora_weights.safetensors"]})
        training_configs.append(method_config)
    # Same source alone does not guarantee the same number of prompt draws.
    for key in ("updates", "accumulation_steps", "prompt_sampling", "seed", "teacher_image_policy"):
        if key not in training_configs[0] or any(c.get(key) != training_configs[0][key] for c in training_configs):
            raise ValueError(f"Training exposure/settings differ across methods: {key}")
    verifier.unchanged()
    return {"schema_version": 1, "status": "complete", "geometry": basis,
            "shared_frozen_sha256": shared_hashes,
            "generation": reference_contract["generation"],
            "heldout_prompts": reference_contract["heldout_prompts"],
            "samples_per_prompt": reference_contract["samples_per_prompt"],
            "training_budget": {k: training_configs[0][k] for k in ("updates", "accumulation_steps", "prompt_sampling")},
            "bootstrap": {"unit": "prompt", "replicates": replicates, "seed": seed,
                          "pairing": "Identical prompt resamples across both axes, checkpoints, and methods",
                          "intervals": "95% marginal percentile intervals; not a joint or simultaneous confidence region"},
            "definitions": {"pickscore_gain": "Mean over prompts of mean(adapted_score - original_score) on paired seeds",
                            "full_feature_drift_per_dimension": "(preservation_squared + projected_drift_squared) / feature_dimension",
                            "complement_feature_drift_per_dimension": "preservation_squared / (feature_dimension - rank)",
                            "projected_feature_drift_per_dimension": "projected_drift_squared / rank"},
            "baseline": {"label": "Original SD1.5", "pickscore_gain": 0., "feature_drift": 0.},
            "limitations": ["Feature drift is a representation-space proxy, not measured style preservation.",
                            "PickScore supplies geometry/labels and evaluation; this is not independent quality evaluation.",
                            "Shared development prompts and one training seed; no final-test or multi-seed claim.",
                            "Lines connect checkpoints in update order; improvement need not be monotonic or Pareto-optimal.",
                            "Matching data and prompt exposure does not equalize GPU compute or training objectives."],
            "points": points}


def write_plots(report, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    output = Path(output)
    colors = dict(zip(METHODS, ("#0072B2", "#D55E00", "#009E73")))

    def axes_values(points, metric):
        y = np.asarray([p["metrics"][metric]["mean"] for p in points])
        ci = np.asarray([p["metrics"][metric]["ci95"] for p in points]).T
        # Percentile bootstrap intervals can rarely exclude the point estimate.
        # Draw interval endpoints directly rather than clipping their extent.
        return y, ci

    def tradeoff(filename, metric, xlabel):
        fig, ax = plt.subplots(figsize=(8, 5.6))
        for method, label in METHODS.items():
            points = [p for p in report["points"] if p["method"] == method]
            x, xci = axes_values(points, metric)
            y, yci = axes_values(points, "pickscore_gain")
            ax.plot(np.r_[0, x], np.r_[0, y], "o-", color=colors[method], label=label)
            ax.hlines(y, xci[0], xci[1], color=colors[method], alpha=.45)
            ax.vlines(x, yci[0], yci[1], color=colors[method], alpha=.45)
            for xx, yy, point in zip(x, y, points):
                ax.annotate(str(point["step"]), (xx, yy), xytext=(5, 5), textcoords="offset points", fontsize=8)
        ax.scatter([0], [0], color="black", marker="*", s=100, zorder=5, label="Original SD1.5")
        ax.axhline(0, color="gray", lw=.7, ls="--")
        ax.set(xlabel=xlabel, ylabel="Paired mean PickScore gain", title="Checkpoint trajectories on matched development prompts")
        ax.grid(alpha=.18)
        ax.legend(fontsize=9)
        fig.text(.5, .02, "Numbers: optimizer updates. Bars: 95% marginal prompt-bootstrap intervals.\nFeature drift is a proxy, not measured style preservation.", ha="center", fontsize=8)
        fig.tight_layout(rect=(0, .08, 1, 1))
        for suffix in ("png", "pdf"):
            fig.savefig(output / f"{filename}.{suffix}", dpi=180)
        plt.close(fig)

    tradeoff("tradeoff", "full_feature_drift_per_dimension", "Mean squared full PickScore-feature drift per dimension")
    tradeoff("complement-tradeoff", "complement_feature_drift_per_dimension", "Mean squared drift outside reward subspace per dimension")
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.7))
    for ax, metric, ylabel in zip(axes, PLOTTED_METRICS[:3],
                                  ("Paired mean PickScore gain", "Full feature drift / dimension", "Outside-subspace drift / dimension")):
        for method, label in METHODS.items():
            points = [p for p in report["points"] if p["method"] == method]
            y, ci = axes_values(points, metric)
            x = np.asarray([p["step"] for p in points])
            ax.plot(np.r_[0, x], np.r_[0, y], "o-", color=colors[method], label=label)
            ax.vlines(x, ci[0], ci[1], color=colors[method], alpha=.5)
        ax.axhline(0, color="gray", lw=.6, ls="--")
        ax.set(xlabel="Optimizer updates", ylabel=ylabel)
        ax.grid(alpha=.18)
    axes[0].legend(fontsize=8)
    fig.suptitle("Training progress on fixed development prompts and generation settings")
    fig.text(.5, .02, "95% marginal prompt-bootstrap intervals; conditional on one trained adapter per method. Feature drift does not measure style directly.", ha="center", fontsize=9)
    fig.tight_layout(rect=(0, .06, 1, .97))
    for suffix in ("png", "pdf"):
        fig.savefig(output / f"progress.{suffix}", dpi=180)
    plt.close(fig)


def export_report(paths, output, **kwargs):
    output = Path(output).resolve()
    for source in paths.values():
        root = Path(source).resolve()
        if output.is_relative_to(root) or root.is_relative_to(output):
            raise ValueError("Plot output must be separate from all trajectory directories")
    if output.exists():
        raise FileExistsError("Use a fresh plot output directory")
    report = load_trajectories(paths, **kwargs)
    output.mkdir(parents=True)
    (output / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    with (output / "trajectories.csv").open("w", newline="") as stream:
        fields = ["method", "step"] + [f"{metric}_{stat}" for metric in PLOTTED_METRICS for stat in ("mean", "ci95_low", "ci95_high")]
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for point in report["points"]:
            row = {"method": point["label"], "step": point["step"]}
            for metric, value in point["metrics"].items():
                row.update({f"{metric}_mean": value["mean"], f"{metric}_ci95_low": value["ci95"][0],
                            f"{metric}_ci95_high": value["ci95"][1]})
            writer.writerow(row)
    write_plots(report, output)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name, label in METHODS.items():
        parser.add_argument(f"--{name}", type=Path, required=True, help=f"Completed trajectory directory for {label}")
    parser.add_argument("--output", type=Path, required=True, help="Fresh sibling plot directory")
    parser.add_argument("--replicates", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=329)
    parser.add_argument("--baseline-tolerance", type=float, default=1e-3)
    args = parser.parse_args()
    report = export_report({name: getattr(args, name) for name in METHODS}, args.output,
                           replicates=args.replicates, seed=args.seed, baseline_tolerance=args.baseline_tolerance)
    print(json.dumps({"status": "complete", "evaluated_checkpoints": len(report["points"]),
                      "output": str(args.output)}, indent=2))


if __name__ == "__main__":
    main()
