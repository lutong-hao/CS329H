"""CPU free-feature oracle on the actual four-prompt OT pilot bank.

This is an algebraic existence/conditioning check, not a realizable-image or
LoRA training result. Teacher assignment is fixed bank order, with no reward
selection. Reconstructed PickScore heads must reproduce saved scores/gradients.
"""
from pathlib import Path
import hashlib
import json
import sys

import torch

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "output/ot-gpu-comparison-20261203/collected/results/ot-comparison"
PROJECTION = ROOT / "output/ot-method-diagnosis-20261203/smoke-reconstructed-head.pt"
sys.path.insert(0, str(ROOT / "output/gpu-diagnostics-20261203/code"))
from distillation.transport import Transport, preservation


def main():
    torch.set_num_threads(2)
    bank = torch.load(SOURCE / "geometry.pt", map_location="cpu", weights_only=True)
    fixed = torch.load(SOURCE / "fixed-inputs.pt", map_location="cpu", weights_only=True)
    projection = torch.load(PROJECTION, map_location="cpu", weights_only=True)["W"].double()
    gram = projection @ projection.T
    geometry = {key: bank[key].double() for key in ("U", "root")}
    transport = Transport(.05)
    original_scores = json.loads((SOURCE / "evaluations/base-training.json").read_text())["records"]
    recorded = {(r["prompt_id"], r["seed"]): r["score"] for r in original_scores}
    rows = []
    for i, pid in enumerate(bank["prompt_ids"]):
        target = bank["teacher_features"][i].double()
        scores = bank["teacher_scores"][i].double()
        gradients = bank["gradients"][i, :len(target)].double()
        projected = target @ projection.T
        norms = projected.norm(dim=-1, keepdim=True)
        units = projected / norms
        tangent = torch.linalg.solve(gram, (gradients @ projection.T).T).T
        individual_heads = norms * tangent + scores[:, None] * units
        head = individual_heads.mean(0)

        def score(features):
            return (torch.nn.functional.normalize(features @ projection.T, dim=-1) * head).sum(-1)

        q = target.detach().requires_grad_(True)
        reconstructed_scores = score(q)
        reconstructed_gradients = torch.autograd.grad(reconstructed_scores.sum(), q)[0]
        score_error = float((reconstructed_scores - scores).abs().max())
        gradient_error = float(((reconstructed_gradients-gradients).norm(dim=-1)/gradients.norm(dim=-1)).max())
        assert score_error < 1e-4 and gradient_error < 1e-5
        original = fixed["original_train_features"][i].double()
        reference_scores = torch.tensor([recorded[pid, seed] for seed in fixed["train_seeds"][i]], dtype=torch.float64)
        baseline_error = float((score(original)-reference_scores).abs().max())
        assert baseline_error < 1e-4
        q = original.detach().requires_grad_(True)
        loss = transport(q[None], target[None], geometry, torch.tensor([i]))
        loss_gradient = torch.autograd.grad(loss, q)[0]
        reward_gradient = torch.autograd.grad(score(q).mean(), q)[0]
        cosine = float((-loss_gradient*reward_gradient).sum() / (loss_gradient.norm()*reward_gradient.norm()))
        endpoint = original + ((target-original) @ geometry["U"]) @ geometry["U"].T
        endpoint_loss = transport(endpoint[None], target[None], geometry, torch.tensor([i]))
        endpoint_preservation = preservation(endpoint, original, geometry["U"])
        original_score = float(score(original).mean())
        endpoint_score = float(score(endpoint).mean())
        rows.append({
            "prompt_id": pid, "images": len(target),
            "head_validation": {"teacher_max_abs_score_error": score_error,
                "teacher_max_relative_gradient_error": gradient_error,
                "independent_baseline_max_abs_score_error": baseline_error,
                "scaled_text_norm": float(head.norm()),
                "head_reconstruction_max_relative_disagreement": float((individual_heads-head).norm(dim=-1).max()/head.norm())},
            "initial_transport": float(loss), "initial_score": original_score,
            "teacher_score": float(scores.mean()),
            "feature_ot_descent_reward_gradient_cosine": cosine,
            "projected_teacher_endpoint_transport": float(endpoint_loss),
            "projected_teacher_endpoint_preservation": float(endpoint_preservation),
            "projected_teacher_endpoint_score": endpoint_score,
            "projected_teacher_endpoint_score_gain": endpoint_score-original_score,
            "projected_teacher_endpoint_feature_displacement_norm": float((endpoint-original).norm()),
        })
    report = {"scope": __doc__, "rows": rows,
              "mean_values_equal_prompts": {key: sum(row[key] for row in rows)/len(rows) for key in (
                  "initial_transport", "initial_score", "teacher_score", "feature_ot_descent_reward_gradient_cosine",
                  "projected_teacher_endpoint_transport", "projected_teacher_endpoint_preservation",
                  "projected_teacher_endpoint_score", "projected_teacher_endpoint_score_gain")},
              "assignment": "Deterministic stored teacher order; no permutation or score selection.",
              "endpoint": "x0 + (teacher-x0) U U^T; exact U from pilot including its stored float32 rounding.",
              "source_hashes": {str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest()
                  for path in (SOURCE / "geometry.pt", SOURCE / "fixed-inputs.pt", PROJECTION, Path(__file__))}}
    destination = ROOT / "output/ot-gpu-comparison-20261203/pilot-feature-oracle.json"
    destination.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps(report["mean_values_equal_prompts"], indent=2))


if __name__ == "__main__":
    main()
