"""Summarize actual-OT adjoints for four gradient-selected cases, not a random sample."""
from __future__ import annotations
import argparse
import json
import math
from pathlib import Path


def read(path):
    return json.loads(path.read_text())


def summarize(records_path, tensor_dir, primary):
    import torch
    records = read(records_path)
    provenance = read(primary/"provenance.json")
    counts = {row["prompt_id"]: count for row, count in zip(provenance["teacher_manifest"]["prompts"], provenance["teacher_counts"])}
    load = lambda path: torch.load(path, map_location="cpu", weights_only=True)
    delta = load(primary/"common-step1-adam-displacement.pt")["delta"].double()
    key = lambda row: (row["prompt_id"], row["sample"], row["seed"])
    baseline = {key(r): r["score"] for r in read(primary/"evaluations/base-training.json")["records"]}
    after = {key(r): r["score"] for r in read(primary/"evaluations/common-step1-training.json")["records"]}
    rows = []
    for r in records:
        steps = r["denoising_adjoint_ratios"]
        ratios = [d["input_to_output_adjoint_norm_ratio"] for d in steps]
        product = math.prod(ratios)
        if not math.isclose(product, r["block_adjoint_ratios"]["all_denoising"], rel_tol=1e-12):
            raise ValueError("Denoising boundary adjoints fail to telescope")
        f, p = r["ot_vs_negative_reward_feature_cotangent"], r["ot_vs_negative_reward_parameter_gradient"]
        row = {"prompt_id": r["prompt_id"], "sample": r["sample"], "seed": r["seed"],
               "selection_reasons": r["selection_reasons"], "validated": r["validated"],
               "exact_feature_reproduction": r["feature_reproduction_exact"],
               "parameter_vjp_norm_relative_difference": r["parameter_vjp_norm_relative_difference"],
               "ot_feature_cotangent_norm": r["ot_feature_cotangent_norm"], "ot_parameter_vjp_norm": r["parameter_vjp_norm"],
               "block_adjoint_ratios": r["block_adjoint_ratios"],
               "early_steps_0_through_4_adjoint_ratio": math.prod(ratios[:5]),
               "prefix_steps_0_through_7_adjoint_ratio": math.prod(ratios[:8]),
               "last_two_steps_8_and_9_adjoint_ratio": math.prod(ratios[8:]),
               "largest_three_step_gains": sorted(steps,key=lambda x:x["input_to_output_adjoint_norm_ratio"],reverse=True)[:3],
               "all_step_ratios": ratios,
               "ot_vs_negative_reward_feature_cosine": f["cosine"],
               "ot_vs_negative_reward_parameter_cosine": p["cosine"],
               "ot_directional_parameter_amplification": p["left_norm"]/f["left_norm"],
               "negative_reward_directional_parameter_amplification": p["right_norm"]/f["right_norm"]}
        case_file = tensor_dir/f"case-{r['prompt_id']}-{r['sample']}.pt"
        if case_file.exists():
            tensors = load(case_file)
            gt = tensors["parameter_gradient"].double()
            gr = tensors["negative_reward_parameter_gradient"].double()
            if not math.isclose(float(gt.norm()), r["parameter_vjp_norm"], rel_tol=1e-10):
                raise ValueError("Saved OT gradient norm differs from trace record")
            if not math.isclose(float(gr.norm()), p["right_norm"], rel_tol=1e-10):
                raise ValueError("Saved negative reward gradient norm differs from trace record")
            factor = len(counts)*counts[r["prompt_id"]]
            row["initial_adam_direction_check"] = {
                "weighted_ot_first_order_contribution": float(gt @ delta),
                "weighted_negative_reward_first_order_contribution": float(gr @ delta),
                "predicted_unweighted_individual_score_change": -float(gr @ delta)*factor,
                "actual_unweighted_individual_score_change": after[key(r)]-baseline[key(r)],
                "actual_contribution_to_equal_prompt_mean_score_change": (after[key(r)]-baseline[key(r)])/factor,
                "baseline_score": baseline[key(r)], "after_score": after[key(r)],
                "normalization_factor_undone": factor,
                "meaning": "Negative-reward VJP was normalized by 1/(4*N_prompt); multiplying its negated dot product by4*N gives this individual's local score prediction. Actual change uses the same image seed under the common first Adam update. This is not an estimate of the full-batch reward derivative."}
        else:
            row["initial_adam_direction_check"] = {"status": "waiting_for_case_tensor"}
        rows.append(row)
    return {"scope": __doc__, "records_source": str(records_path.resolve()),
            "cases": rows, "all_validated": all(r["validated"] for r in rows),
            "gain_caveat": "These are directional adjoint norms along actual OT cotangents. They are not operator norms, singular values, or finite-difference validation; latent boundary amplification is not numerically identical to the parameter VJP amplification.",
            "selection_caveat": "Cases were selected by actual initial OT parameter VJP norm: global maximum, piano maximum, lower median, minimum. Four selected cases cannot establish full-batch OT/reward alignment."}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("records",type=Path)
    parser.add_argument("tensors",type=Path)
    parser.add_argument("primary",type=Path)
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    args.output.write_text(json.dumps(summarize(args.records,args.tensors,args.primary),indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    main()
