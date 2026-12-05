"""Independent CPU comparison of full and tail OT gradients at common initialization.

The original full gradient is reused ONLY for the first tail update, where the
parameters, full forward features, targets and feature cotangents are identical.
Subsequent tail gradients are surrogates; no full-gradient prediction is inferred.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import statistics


def read(path):
    return json.loads(path.read_text())


def pair_metrics(a, b):
    aa, bb = a.double(), b.double()
    an, bn = float(aa.norm()), float(bb.norm())
    dot = float(aa @ bb)
    return {"first_norm": an, "second_norm": bn, "dot": dot,
            "cosine": dot/(an*bn) if an and bn else None}


def concentration(rows, key):
    values = [r[key] for r in rows]
    squares = sorted((v*v for v in values), reverse=True)
    return {"images": len(rows), "minimum_norm": min(values), "median_norm": statistics.median(values),
            "maximum_norm": max(values), "top5_squared_norm_fraction": sum(squares[:5])/sum(squares) if sum(squares) else None}


def first_gradient_check(primary, tail):
    import torch
    full_label = "common-step1"
    tail_label = "tail2-lambda0.01-step1"
    files = {
        "full_gradient": primary/f"{full_label}-parameter-gradients.pt",
        "tail_gradient": tail/f"{tail_label}-parameter-gradients.pt",
        "full_gradient_report": primary/f"gradients/{full_label}.json",
        "tail_gradient_report": tail/f"gradients/{tail_label}.json",
        "original_inputs": primary/"fixed-inputs.pt",
        "tail_inputs": tail/f"{tail_label}-before-features.pt",
        "tail_provenance": tail/"provenance.json",
    }
    missing = [str(p) for p in files.values() if not p.exists()]
    if missing:
        return {"status": "waiting", "missing": missing}
    tail_provenance = read(files["tail_provenance"])
    for name, expected in tail_provenance["source_file_hashes"].items():
        if hashlib.sha256((primary/name).read_bytes()).hexdigest() != expected:
            raise ValueError(f"Tail control source artifact differs: {name}")
    load = lambda p: torch.load(p, map_location="cpu", weights_only=True)
    full = load(files["full_gradient"])
    truncated = load(files["tail_gradient"])
    original_features = load(files["original_inputs"])["original_train_features"]
    initial = load(files["tail_inputs"])
    if len(initial["features"]) != len(original_features):
        raise ValueError("Initial feature bank prompt counts differ")
    if not all(torch.equal(a, b) for a, b in zip(initial["features"], original_features)):
        raise ValueError("Tail control first-step features differ from the original baseline")
    if any(torch.count_nonzero(g) for g in initial["preservation_cotangents"]):
        raise ValueError("Initial preservation cotangent must be zero")
    if not all(torch.equal(a, b) for a,b in zip(initial["transport_cotangents"], initial["total_cotangents"])):
        raise ValueError("Initial total cotangent must equal transport cotangent")
    gf, gt = full["vectors"][0], truncated["vectors"][0]
    if gf.shape != gt.shape:
        raise ValueError("Parameter gradient layouts differ")
    full_report = read(files["full_gradient_report"])
    tail_report = read(files["tail_gradient_report"])
    key = lambda row: (row["prompt_id"], row["sample"], row["seed"])
    full_rows = {key(r): r for r in full_report["per_image"]}
    tail_rows = {key(r): r for r in tail_report["per_image"]}
    if set(full_rows) != set(tail_rows) or len(full_rows) != len(full_report["per_image"]) or len(tail_rows) != len(tail_report["per_image"]):
        raise ValueError("Full and truncated per-image identities differ or duplicate")
    rows = [{"prompt_id": k[0], "sample": k[1], "seed": k[2],
             "full_vjp_norm": full_rows[k]["norm"], "tail_vjp_norm": tail_rows[k]["norm"],
             "tail_over_full_norm": tail_rows[k]["norm"]/full_rows[k]["norm"] if full_rows[k]["norm"] else None}
            for k in sorted(full_rows)]
    result = {
        "status": "measured", "scope": __doc__, "first_features_bitwise_equal": True,
        "protected_primary_source_hashes_match": True,
        "first_preservation_cotangent_exactly_zero": True,
        "full_replay_max_feature_error": full_report["max_feature_replay_error"],
        "tail_replay_max_feature_error": tail_report["max_feature_replay_error"],
        "global_full_vs_tail_gradient": pair_metrics(gf, gt),
        "full_per_image_concentration": concentration(rows, "full_vjp_norm"),
        "tail_per_image_concentration": concentration(rows, "tail_vjp_norm"),
        "median_paired_tail_over_full_vjp_norm": statistics.median([r["tail_over_full_norm"] for r in rows if r["tail_over_full_norm"] is not None]),
        "per_image": rows,
        "per_prompt_gradient_comparison": [pair_metrics(f[0], t[0]) for f,t in zip(full["per_prompt_vectors"],truncated["per_prompt_vectors"])],
        "causal_scope": "At this shared initialization the full objective and input feature cotangents agree; the tested change is which denoising steps contribute to the parameter backward pass. Numerical gradient accuracy remains a separate question.",
    }
    full_delta_file = primary/f"{full_label}-adam-displacement.pt"
    tail_delta_file = tail/f"{tail_label}-adam-displacement.pt"
    if full_delta_file.exists() and tail_delta_file.exists():
        df, dt = load(full_delta_file)["delta"], load(tail_delta_file)["delta"]
        result["actual_adam_displacements_full_vs_tail"] = pair_metrics(df, dt)
        result["first_directional_predictions"] = {
            "full_gradient_dot_full_adam_delta": float(gf.double() @ df.double()),
            "full_gradient_dot_tail_adam_delta": float(gf.double() @ dt.double()),
            "tail_adam_full_objective_descent_cosine": -float(gf.double() @ dt.double())/float(gf.double().norm()*dt.double().norm()),
            "tail_surrogate_dot_tail_adam_delta": float(gt.double() @ dt.double()),
            "tail_surrogate_dot_full_adam_delta": float(gt.double() @ df.double()),
            "meaning": "All four products are evaluated at the common initialization. Only products using the saved full gradient are full-objective first-order predictions. None proves a finite step decreases the objective.",
        }
        update_path = tail/f"updates/{tail_label}.json"
        if update_path.exists():
            update = read(update_path)
            result["first_actual_objective_change"] = update["after"]["total"]-update["before"]["total"]
            result["first_actual_transport_change"] = update["after"]["transport"]-update["before"]["transport"]
            result["first_actual_preservation_change"] = update["after"]["preservation"]-update["before"]["preservation"]
    return result


def summarize(primary, tail):
    result = {"primary_source": str(primary.resolve()), "tail_source": str(tail.resolve()),
              "first_gradient_comparison": first_gradient_check(primary, tail),
              "complete": read(tail/"complete.json") if (tail/"complete.json").exists() else None,
              "updates": [], "paired_evaluations": []}
    for path in sorted((tail/"updates").glob("*.json")):
        update = read(path)
        if update.get("event") != "update":
            continue
        before, after = update["before"], update["after"]
        result["updates"].append({"label": update["label"], "step": update["step"],
            "actual_change": {k: after[k]-before[k] for k in ("transport", "preservation", "total")},
            "before": before, "after": after,
            "surrogate_gradient_dot_actual_delta": update["surrogate_gradient_dot_actual_delta"],
            "gradient_norm": update["raw_gradient_norm"], "actual_update_norm": update["actual_parameter_update"]["norm"],
            "prediction_caveat": update["prediction_caveat"]})
        gradient_path=tail/f"gradients/{update['label']}.json"
        if gradient_path.exists():
            gradient_report=read(gradient_path)
            result["updates"][-1]["gradient_distribution"]={
                "top5_image_squared_norm_fraction":gradient_report["top5_image_gradient_energy_fraction"],
                "coherence":gradient_report["coherence"],
                "maximum_per_image_vjp_norm":max(r["norm"] for r in gradient_report["per_image"]),
                "maximum_feature_replay_error":gradient_report["max_feature_replay_error"],
            }
    for split in ("training", "heldout-noise"):
        base_file = primary/f"evaluations/base-{split}.json"
        if not base_file.exists():
            continue
        base = {(r["prompt_id"], r["seed"]): r["score"] for r in read(base_file)["records"]}
        for path in sorted((tail/"evaluations").glob(f"tail2-*-{split}.json")):
            evaluation = read(path)
            rows = evaluation["records"]
            keys = [(r["prompt_id"], r["seed"]) for r in rows]
            if set(keys) != set(base) or len(keys) != len(set(keys)):
                raise ValueError("Tail evaluation is not paired to the original baseline")
            prompts = sorted({k[0] for k in keys})
            gains = {str(pid): statistics.mean(r["score"]-base[(pid, r["seed"])] for r in rows if r["prompt_id"] == pid) for pid in prompts}
            result["paired_evaluations"].append({"label": evaluation["label"], "split": split,
                "images": len(rows), "equal_prompt_mean_score_gain": statistics.mean(gains.values()),
                "per_prompt_mean_score_gain": gains,
                "scope": "Same four training prompts, new noise" if split == "heldout-noise" else "Fixed training batch"})
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("primary", type=Path)
    parser.add_argument("tail", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = summarize(args.primary, args.tail)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False)+"\n")


if __name__ == "__main__":
    main()
