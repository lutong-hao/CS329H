"""Independently summarize partial or complete OT pilot results; no GPU work."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import statistics
import sys


def initial_amplification(source):
    """Compare weighted feature cotangents with their measured parameter VJPs."""
    paths = [source / "geometry.pt", source / "fixed-inputs.pt",
             source / "gradients/common-step1.json"]
    if not all(path.exists() for path in paths):
        return {"status": "waiting_for_inputs", "missing": [str(p.name) for p in paths if not p.exists()]}
    import torch
    code = Path(__file__).resolve().parents[1] / "gpu-diagnostics-20261203/code"
    sys.path.insert(0, str(code))
    from gpu_ot_comparison import weighted_feature_cotangents
    bank = torch.load(paths[0], map_location="cpu", weights_only=True)
    fixed = torch.load(paths[1], map_location="cpu", weights_only=True)
    measured = read(paths[2])
    refs = fixed["original_train_features"]
    targets = bank["teacher_features"]
    geometry = {key: bank[key] for key in ("U", "root")}
    provenance = read(source / "provenance.json")
    cotangents = weighted_feature_cotangents(refs, refs, targets, geometry, 0., provenance["config"]["epsilon"])
    measured_rows = {(r["prompt_id"], r["sample"]): r for r in measured["per_image"]}
    rows = []
    for i, (pid, gradients, seeds) in enumerate(zip(bank["prompt_ids"], cotangents["transport_grads"], fixed["train_seeds"])):
        for j, (cotangent, seed) in enumerate(zip(gradients, seeds)):
            actual = measured_rows[pid, j]
            if actual["seed"] != seed:
                raise ValueError("Parameter VJP and recomputed feature cotangent seeds differ")
            norm = float(cotangent.double().norm())
            rows.append({"prompt_id": pid, "prompt_index": i, "sample": j, "seed": seed,
                         "feature_cotangent_norm": norm, "parameter_vjp_norm": actual["norm"],
                         "directional_amplification": actual["norm"] / norm if norm else None})
    if len(rows) != len(measured_rows):
        raise ValueError("Feature and parameter VJP sample counts differ")

    def distribution(values):
        values = sorted(values)
        if not values:
            return None
        def quantile(q):
            x = (len(values)-1)*q; lo = int(x); hi = min(lo+1, len(values)-1)
            return values[lo] + (x-lo)*(values[hi]-values[lo])
        return {"min": values[0], "median": quantile(.5), "p90": quantile(.9),
                "p95": quantile(.95), "max": values[-1]}

    def summarize_rows(selected):
        fg = [r["feature_cotangent_norm"] for r in selected]
        pg = [r["parameter_vjp_norm"] for r in selected]
        fa = [r["directional_amplification"] for r in selected if r["directional_amplification"] is not None]
        feature_energy = sorted((v*v for v in fg), reverse=True)
        parameter_energy = sorted((v*v for v in pg), reverse=True)
        centered_feature = [v-statistics.mean(fg) for v in fg]
        centered_parameter = [v-statistics.mean(pg) for v in pg]
        denominator = math.sqrt(math.fsum(v*v for v in centered_feature)
                                * math.fsum(v*v for v in centered_parameter))
        correlation = (math.fsum(a*b for a, b in zip(centered_feature, centered_parameter))
                       / denominator if denominator else None)
        return {"images": len(selected), "feature_cotangent_norm": distribution(fg),
                "parameter_vjp_norm": distribution(pg), "directional_amplification": distribution(fa),
                "feature_top5_energy_fraction": sum(feature_energy[:5])/sum(feature_energy) if sum(feature_energy) else None,
                "parameter_top5_energy_fraction": sum(parameter_energy[:5])/sum(parameter_energy) if sum(parameter_energy) else None,
                "feature_parameter_norm_correlation": correlation}

    output = {"status": "measured", "per_image": rows, "global": summarize_rows(rows),
              "per_prompt": [{"prompt_id": pid, **summarize_rows([r for r in rows if r["prompt_id"] == pid])}
                             for pid in bank["prompt_ids"]],
              "largest_parameter_vjps": sorted(rows, key=lambda r: r["parameter_vjp_norm"], reverse=True)[:10],
              "largest_amplifications": sorted((r for r in rows if r["directional_amplification"] is not None),
                                                key=lambda r: r["directional_amplification"], reverse=True)[:10],
              "cpu_feature_transport": cotangents["transport"],
              "normalization": "Feature cotangents include equal within-prompt OT mass and the 1/4 prompt factor exactly once.",
              "meaning": "||J_theta^T v|| / ||v|| for each actual OT cotangent direction; not a Jacobian operator norm.",
              "numerical_caveat": "Feature cotangents recomputed in float32 on CPU from exact saved frozen tensors; measured parameter VJPs came from the GPU. Device roundoff can differ."}
    update = source / "updates/common-step1.json"
    if update.exists():
        output["cpu_minus_original_gpu_feature_transport"] = cotangents["transport"] - read(update)["before"]["transport"]
    return output


def read(path):
    return json.loads(path.read_text())


def mean(values):
    return statistics.mean(values) if values else None


def summarize(source):
    source = Path(source)
    result = {
        "source": str(source.resolve()),
        "scope": "Four-prompt fresh-geometry fixed-batch pilot; not original OT250 replay or held-out-prompt evidence.",
        "complete": read(source / "complete.json") if (source / "complete.json").exists() else None,
        "partial": read(source / "partial.json") if (source / "partial.json").exists() else None,
        "resume_provenance": read(source / "resume-provenance.json") if (source / "resume-provenance.json").exists() else None,
        "updates": [], "gradient_diagnostics": [], "paired_evaluations": [],
    }
    updates = [read(p) for p in sorted((source / "updates").glob("*.json"))]
    for row in updates:
        before, after = row["before"], row["after"]
        delta = {key: after[key] - before[key] for key in ("transport", "preservation", "total")}
        predicted = row["predicted_total_loss_change"]
        diagnostic = {
            "label": row["label"], "step": row["step"], "lambda": row["preservation_weight"],
            "observed_change": delta, "predicted_total_change": predicted,
            "observed_over_predicted_total_change": delta["total"] / predicted if predicted else None,
            "predicted_descent": predicted < 0, "observed_descent": delta["total"] < 0,
            "prediction_sign_disagrees": predicted * delta["total"] < 0,
            "linearization_residual": delta["total"] - predicted,
            "raw_gradient_norm": row["raw_gradient_norm"],
            "actual_update_norm": row["actual_parameter_update"]["norm"],
            "actual_update_descent_cosine": row["descent_update_cosine"],
            "score_gain_equal_prompts": mean([a-b for a, b in zip(row["after_prompt_scores"], row["before_prompt_scores"])]),
            "score_gain_per_prompt": [a-b for a, b in zip(row["after_prompt_scores"], row["before_prompt_scores"])],
            "objective_change_per_prompt": [
                (a["transport"] - b["transport"]) + row["preservation_weight"] * (a["preservation"] - b["preservation"])
                for a, b in zip(after["per_prompt"], before["per_prompt"])],
        }
        # Component vectors are available at the shared second-step point.
        component_file = source / "shared-step2-components-parameter-gradients.pt"
        displacement_file = source / f"{row['label']}-adam-displacement.pt"
        if row["step"] == 2 and component_file.exists() and displacement_file.exists():
            import torch
            gt, gp = torch.load(component_file, map_location="cpu", weights_only=True)["vectors"]
            displacement = torch.load(displacement_file, map_location="cpu", weights_only=True)["delta"]
            pt = float(gt.double() @ displacement.double())
            pp = float(gp.double() @ displacement.double())
            diagnostic["actual_adam_component_predictions"] = {
                "transport_change": pt, "preservation_change_unweighted": pp,
                "recombined_total_change": pt + row["preservation_weight"] * pp,
                "total_prediction_recombination_error": pt + row["preservation_weight"] * pp - predicted,
            }
        gradient_file = component_file if row["step"] == 2 else source / f"{row['label']}-parameter-gradients.pt"
        if gradient_file.exists() and displacement_file.exists():
            import torch
            saved = torch.load(gradient_file, map_location="cpu", weights_only=True)
            displacement = torch.load(displacement_file, map_location="cpu", weights_only=True)["delta"].double()
            prompt_vectors = saved.get("per_prompt_vectors", [])
            contributions = []
            for vectors in prompt_vectors:
                g = vectors[0].double()
                if saved["components"]:
                    g = g + row["preservation_weight"] * vectors[1].double()
                contributions.append(float(g @ displacement))
            diagnostic["predicted_weighted_prompt_contributions"] = contributions
            diagnostic["predicted_unweighted_prompt_objective_changes"] = [len(prompt_vectors)*v for v in contributions]
            diagnostic["prompt_prediction_normalization"] = "Saved per-prompt VJP sums contain the 1/4 prompt factor; unweighted changes undo it."
        result["updates"].append(diagnostic)

    step2 = [row for row in updates if row["step"] == 2]
    result["step2_common_start"] = {
        "arms_observed": len(step2),
        "identical_transport_preservation_and_scores": all(
            row["before"]["transport"] == step2[0]["before"]["transport"]
            and row["before"]["preservation"] == step2[0]["before"]["preservation"]
            and row["before"]["per_prompt"] == step2[0]["before"]["per_prompt"]
            and row["before_prompt_scores"] == step2[0]["before_prompt_scores"] for row in step2)
            if step2 else None,
        "note": "This checks recorded features/objectives; CPU contract tests separately verify deep Adam-state restoration.",
    }
    for path in sorted((source / "gradients").glob("*.json")):
        row = read(path)
        norms = [r["norm"] for r in row["per_image"]]
        squared = sorted([v*v for v in norms], reverse=True)
        item = {
            "label": row["label"], "images": len(norms), "components": row["components"],
            "gradient_norm": row["global"]["norm"],
            "coherence_recomputed": row["global"]["norm"] / sum(norms) if sum(norms) else None,
            "largest_image_norm_fraction": max(norms) / sum(norms) if sum(norms) else None,
            "top5_image_vjp_energy_fraction": sum(squared[:5]) / sum(squared) if sum(squared) else None,
            "feature_replay_max_abs": row["max_feature_replay_error"],
            "per_prompt": row["per_prompt"],
            "norm_quantiles": {"minimum": min(norms), "median": statistics.median(norms), "maximum": max(norms)},
        }
        if row["components"]:
            nt, np, dot = row["global"]["norm"], row["global"]["other_norm"], row["global"]["dot"]
            item["unweighted_preservation_over_transport_norm"] = np / nt if nt else None
            item["component_cosine"] = row["global"]["cosine"]
            preservation_norms = [r["other_norm"] for r in row["per_image"]]
            preservation_squared = sorted((v*v for v in preservation_norms), reverse=True)
            image_cosines = [r["cosine"] for r in row["per_image"] if r["cosine"] is not None]
            item["preservation_concentration"] = {
                "top5_image_vjp_energy_fraction": sum(preservation_squared[:5]) / sum(preservation_squared) if sum(preservation_squared) else None,
                "coherence": np / sum(preservation_norms) if sum(preservation_norms) else None,
                "largest_image_norm_fraction": max(preservation_norms) / sum(preservation_norms) if sum(preservation_norms) else None,
            }
            item["per_image_component_alignment"] = {
                "negative_cosine_count": sum(v < 0 for v in image_cosines),
                "nonzero_component_image_count": len(image_cosines),
                "minimum_cosine": min(image_cosines) if image_cosines else None,
                "median_cosine": statistics.median(image_cosines) if image_cosines else None,
                "maximum_cosine": max(image_cosines) if image_cosines else None,
                "note": "Individual image gradients can oppose even when every prompt aggregate and the full aggregate are positively aligned.",
            }
            item["lambda_cases"] = []
            for lam in (0., .001, .01):
                item["lambda_cases"].append({
                    "lambda": lam, "weighted_preservation_over_transport_norm": lam*np/nt if nt else None,
                    "combined_norm_from_components": math.sqrt(max(0., nt*nt + lam*lam*np*np + 2*lam*dot)),
                    "transport_derivative_along_negative_combined_gradient": -nt*nt - lam*dot,
                    "preservation_derivative_along_negative_combined_gradient": -dot - lam*np*np,
                    "note": "Plain-gradient predictions; actual Adam component predictions above incorporate its coordinate scaling and moments.",
                })
        result["gradient_diagnostics"].append(item)

    for split in ("training", "heldout-noise"):
        base_file = source / "evaluations" / f"base-{split}.json"
        if not base_file.exists():
            continue
        baseline = read(base_file)
        base = {(r["prompt_id"], r["seed"]): r["score"] for r in baseline["records"]}
        for path in sorted((source / "evaluations").glob(f"*-{split}.json")):
            current = read(path)
            if path == base_file:
                continue
            rows = current["records"]
            keys = [(r["prompt_id"], r["seed"]) for r in rows]
            matched = set(keys) == set(base) and len(keys) == len(set(keys))
            per_prompt = {}
            if matched:
                for r in rows:
                    per_prompt.setdefault(str(r["prompt_id"]), []).append(r["score"]-base[r["prompt_id"], r["seed"]])
            gains = {pid: mean(values) for pid, values in per_prompt.items()}
            result["paired_evaluations"].append({
                "label": current["label"], "split": split, "matching_unique_prompt_seed_pairs": matched,
                "prompt_count": len(gains), "sample_count": len(rows),
                "mean_score_gain_equal_prompts": mean(list(gains.values())), "per_prompt_mean_gain": gains,
                "scope": "New noise on the same four fitted prompts" if split == "heldout-noise" else "Fixed training noise",
            })
    result["initial_feature_to_parameter_amplification"] = initial_amplification(source)
    # The common update was executed with lambda=0 because its preservation
    # gradient is exactly zero at initialization. Its finite preservation cost
    # must still count when evaluating either penalized arm's first step.
    by_label = {row["label"]: row for row in updates}
    common = by_label.get("common-step1")
    result["arm_trajectories"] = []
    if common is not None:
        if common["before"]["preservation"] != 0:
            raise ValueError("Shared-first-step interpretation requires zero initial drift")
        for lam in (0., .001, .01):
            labels = ["common-step1", f"lambda{lam:g}-step2", f"lambda{lam:g}-step3"]
            rows = []
            for label in labels:
                if label not in by_label:
                    continue
                update = by_label[label]
                before, after = update["before"], update["after"]
                start = before["transport"] + lam * before["preservation"]
                end = after["transport"] + lam * after["preservation"]
                rows.append({"label": label, "step": update["step"],
                             "before_objective": start, "after_objective": end,
                             "actual_objective_change": end-start,
                             "predicted_objective_change": update["predicted_total_loss_change"],
                             "matching_change": after["transport"]-before["transport"],
                             "preservation_change": after["preservation"]-before["preservation"],
                             "resumed": update.get("resumed", False)})
            final = by_label[rows[-1]["label"]]["after"]
            result["arm_trajectories"].append({
                "lambda": lam, "primary_original_method_weight": lam == .01,
                "completed_steps": len(rows), "steps": rows,
                "initial_transport": common["before"]["transport"],
                "final_transport": final["transport"], "final_preservation": final["preservation"],
                "final_objective": final["transport"] + lam * final["preservation"],
                "final_objective_change_from_initial": final["transport"] + lam * final["preservation"] - common["before"]["transport"],
                "objective_descent_step_count": sum(row["actual_objective_change"] < 0 for row in rows),
                "matching_descent_step_count": sum(row["matching_change"] < 0 for row in rows),
                "note": "Every arm shares the first parameter update. Its zero initial preservation gradient makes the first directional prediction common, but its nonzero finite preservation cost is charged at each arm's lambda. Lambda .01 is the original method weight; 0 and .001 are ablations.",
            })
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = summarize(args.source)
    serialized = json.dumps(result, indent=2, allow_nan=False) + "\n"
    if args.output:
        args.output.write_text(serialized)
    else:
        print(serialized, end="")


if __name__ == "__main__":
    main()
