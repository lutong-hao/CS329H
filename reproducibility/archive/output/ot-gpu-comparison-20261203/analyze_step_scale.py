"""Independently verify all recorded OT scale-sweep values and original Adam direction."""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import statistics
import sys


def read(path):
    return json.loads(path.read_text())


def summarize(source, primary):
    import torch
    code = Path(__file__).resolve().parents[1]/"gpu-diagnostics-20261203/code"
    sys.path.insert(0, str(code))
    from gpu_ot_step_scale import interpolate_parameters
    provenance = read(source/"provenance.json")
    for name, expected in provenance["source_file_hashes"].items():
        if hashlib.sha256((primary/name).read_bytes()).hexdigest() != expected:
            raise ValueError(f"Original artifact changed: {name}")
    summaries, records = read(source/"summaries.json"), read(source/"records.json")
    load = lambda path: torch.load(path, map_location="cpu", weights_only=True)
    endpoint = load(primary/"shared-step1-state.pt")["parameters"]
    recorded = load(primary/"common-step1-adam-displacement.pt")
    delta = recorded["delta"]
    parts = [v.reshape(shape) for v,shape in zip(delta.split([v.numel() for v in endpoint]), recorded["parameter_shapes"])]
    initial = [p-d for p,d in zip(endpoint,parts)]
    assert all(torch.count_nonzero(parts[i]) == 0 for i in range(0,len(parts),2))
    assert all(torch.count_nonzero(initial[i]) == 0 for i in range(1,len(parts),2))
    gradient = load(primary/"common-step1-parameter-gradients.pt")["vectors"][0].double()
    key = lambda r: (r["prompt_id"],r["sample"],r["seed"])
    primary_baseline = {key(r):r["score"] for r in read(primary/"evaluations/base-training.json")["records"]}
    zero = next(row for row in summaries if row["scale"] == 0)
    baseline_rows = [r for r in records if r["scale"] == 0]
    baseline_scores = {key(r):r["score"] for r in baseline_rows}
    if baseline_scores != primary_baseline:
        raise ValueError("Scale0 per-image scores differ from primary baseline")
    prompt_ids = sorted({k[0] for k in baseline_scores})
    rows = []
    for summary in summaries:
        scale = summary["scale"]
        raw = [r for r in records if r["scale"] == scale]
        keys = [key(r) for r in raw]
        if set(keys) != set(baseline_scores) or len(keys) != len(set(keys)):
            raise ValueError("Scale image identities differ or duplicate")
        raw_prompt_means = {pid:statistics.mean(r["score"] for r in raw if r["prompt_id"] == pid) for pid in prompt_ids}
        paired_gains = {pid:statistics.mean(r["score"]-baseline_scores[key(r)] for r in raw if r["prompt_id"] == pid) for pid in prompt_ids}
        summary_means = {r["prompt_id"]:r["score"] for r in summary["per_prompt"]}
        mean_difference = max(abs(raw_prompt_means[pid]-summary_means[pid]) for pid in prompt_ids)
        if mean_difference > 4e-6:
            raise ValueError("Recorded image scores and batch-scored prompt means differ excessively")
        recomputed_t = statistics.mean(p["transport"] for p in summary["per_prompt"])
        recomputed_p = statistics.mean(p["preservation"] for p in summary["per_prompt"])
        assert recomputed_t == summary["transport"] and recomputed_p == summary["preservation"]
        candidate = interpolate_parameters(initial,endpoint,scale)
        actual_delta = torch.cat([(b-a).reshape(-1) for a,b in zip(initial,candidate)]).double()
        prediction = float(actual_delta @ gradient)
        prediction_error = prediction-summary["predicted_transport_change"]
        norm_error = float(actual_delta.norm())-summary["actual_displacement_norm"]
        assert abs(prediction_error) < 1e-12 and abs(norm_error) < 1e-12
        changes = {str(lam):recomputed_t+lam*recomputed_p-zero["transport"]-lam*zero["preservation"] for lam in (0.,.001,.01)}
        for lam in (0.,.001,.01):
            assert summary["total_for_preservation_weight"][str(lam)] == recomputed_t+lam*recomputed_p
        dt = recomputed_t-zero["transport"]
        rows.append({"scale":scale,"images":len(raw),"per_prompt_counts":{str(pid):sum(r["prompt_id"]==pid for r in raw) for pid in prompt_ids},
            "transport_change":dt,"preservation":recomputed_p,"objective_changes_by_lambda":changes,
            "predicted_transport_change_verified":prediction,"actual_over_predicted_transport_change":dt/prediction if prediction else None,
            "transport_linearization_relative_error":abs(dt-prediction)/abs(prediction) if prediction else None,
            "actual_parameter_displacement_norm_verified":float(actual_delta.norm()),
            "equal_prompt_mean_score_gain_from_individual_records":statistics.mean(paired_gains.values()),
            "reported_batch_score_gain":summary["score_change_vs_zero"],
            "per_prompt_paired_score_gains":{str(k):v for k,v in paired_gains.items()},
            "maximum_individual_vs_batched_prompt_mean_score_difference":mean_difference,
            "first_step_equivalent_learning_rate":scale*1e-5,
            "equivalent_rate_scope":"First Adam update only, with identical fresh moments and zero-output LoRA initialization."})
    best=min(rows,key=lambda r:r["objective_changes_by_lambda"]["0.01"])
    return {"scope":__doc__,"source":str(source.resolve()),"all_primary_artifact_hashes_match":True,
            "baseline_per_image_scores_exactly_match_primary":True,
            "baseline_features_max_abs_difference":zero["baseline_feature_reproduction_max_abs"],
            "primary_endpoint_transport_difference":summaries[-1]["primary_endpoint_transport_difference"],
            "primary_endpoint_preservation_difference":summaries[-1]["primary_endpoint_preservation_difference"],
            "records":rows,"initial_transport":zero["transport"],
            "original_lambda_0_01_descending_scales":[r["scale"] for r in rows if r["objective_changes_by_lambda"]["0.01"]<0],
            "best_observed_original_objective_scale":best["scale"],
            "best_observed_original_objective_change":best["objective_changes_by_lambda"]["0.01"],
            "best_observed_relative_original_objective_improvement":-best["objective_changes_by_lambda"]["0.01"]/zero["transport"],
            "caveat":"Fixed-training-batch evaluation of one Adam direction, not repeated training or held-out improvement. Best observed is descriptive; no checkpoint was selected or published. Deterministic repetition does not bound perturbation-induced FP32 roundoff, and the smallest-scale secants do not establish asymptotic derivative agreement."}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source",type=Path)
    parser.add_argument("primary",type=Path)
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    args.output.write_text(json.dumps(summarize(args.source,args.primary),indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    main()
