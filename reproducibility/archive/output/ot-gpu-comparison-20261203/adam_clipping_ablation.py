"""CPU first-step Adam controls using the actual saved OT gradient and parameters.

This measures parameter displacement only. It does not predict or evaluate images,
transport, preservation, or reward after any alternative update.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch


def compare(a, b):
    aa, bb = a.double(), b.double()
    denominator = float(bb.norm())
    return {
        "norm": float(aa.norm()),
        "norm_ratio_to_reference": float(aa.norm()) / denominator,
        "relative_l2_difference": float((aa - bb).norm()) / denominator,
        "maximum_absolute_difference": float((aa - bb).abs().max()),
        "cosine_to_reference": float((aa @ bb) / (aa.norm() * bb.norm())),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    load = lambda name: torch.load(args.source / name, map_location="cpu", weights_only=True)
    saved = load("shared-step1-state.pt")
    recorded = load("common-step1-adam-displacement.pt")
    gradient = load("common-step1-parameter-gradients.pt")["vectors"][0]
    post = saved["parameters"]
    shapes = recorded["parameter_shapes"]
    delta = recorded["delta"]
    assert len(post) == len(shapes)
    sizes = [p.numel() for p in post]
    assert sum(sizes) == delta.numel() == gradient.numel()
    delta_parts = [v.reshape(shape) for v, shape in zip(delta.split(sizes), shapes)]
    initial = [p - d for p, d in zip(post, delta_parts)]
    # In the zero-output LoRA initialization, each A has zero first derivative,
    # and each B starts at exactly zero. This permits exact reconstruction.
    assert len(post) % 2 == 0
    assert all(torch.count_nonzero(delta_parts[i]) == 0 for i in range(0, len(post), 2))
    assert all(torch.count_nonzero(initial[i]) == 0 for i in range(1, len(post), 2))
    assert all(torch.equal(p, x + d) for p, x, d in zip(post, initial, delta_parts))
    group = saved["optimizer"]["param_groups"][0]
    assert len(saved["optimizer"]["param_groups"]) == 1
    assert group["weight_decay"] == 0 and not group["amsgrad"] and not group["maximize"]
    assert all(float(state["step"]) == 1 for state in saved["optimizer"]["state"].values())
    raw_parts = [v.reshape(shape) for v, shape in zip(gradient.split(sizes), shapes)]
    results, cpu_baseline = [], None
    for learning_rate in [1e-5, 1e-6]:
        for threshold in [1., .1, .01]:
            params = [torch.nn.Parameter(x.clone()) for x in initial]
            optimizer = torch.optim.AdamW(
                params, lr=learning_rate, betas=tuple(group["betas"]),
                eps=group["eps"], weight_decay=0,
                amsgrad=False, maximize=False, foreach=False, fused=False,
            )
            for p, g in zip(params, raw_parts):
                p.grad = g.clone()
            raw_norm = float(torch.nn.utils.clip_grad_norm_(params, threshold, error_if_nonfinite=True))
            clipped = torch.cat([p.grad.flatten() for p in params])
            optimizer.step()
            actual = torch.cat([(p.detach() - x).flatten() for p, x in zip(params, initial)])
            # First-step AdamW with zero weight decay equals this coordinate rule.
            closed_form = -learning_rate * clipped / (clipped.abs() + group["eps"])
            assert torch.allclose(actual, closed_form, atol=3e-11, rtol=1e-6)
            if cpu_baseline is None:
                cpu_baseline = actual.clone()
            results.append({
                "learning_rate": learning_rate,
                "global_clip_threshold": threshold,
                "raw_gradient_norm": raw_norm,
                "clipped_gradient_norm": float(clipped.double().norm()),
                "actual_displacement_vs_cpu_original_settings": compare(actual, cpu_baseline),
                "actual_displacement_vs_gpu_recorded": compare(actual, delta),
                "closed_form_maximum_absolute_error": float((actual - closed_form).abs().max()),
                "nonzero_displacement_coordinates": int(torch.count_nonzero(actual)),
                "predicted_transport_change": float(actual.double() @ gradient.double()),
            })
    baseline_error = results[0]["actual_displacement_vs_gpu_recorded"]["relative_l2_difference"]
    assert baseline_error < 1e-5, "CPU original-setting update failed to reproduce the saved GPU update"
    output = {
        "scope": __doc__, "source": str(args.source.resolve()),
        "torch_version": torch.__version__, "device": "cpu", "dtype": "float32",
        "parameter_count": delta.numel(), "parameter_tensor_count": len(post),
        "initialization_reconstruction": "Exact: alternating A displacement is zero; all reconstructed B tensors are zero; endpoint roundtrip is bitwise exact.",
        "optimizer": {k: v for k, v in group.items() if k != "params"},
        "results": results,
        "interpretation_limit": "First-step optimizer mechanics only. Gradient clipping is approximately cancelled by Adam's coordinate normalization, up to epsilon; a lower learning rate scales parameter displacement. Neither control establishes loss descent or functional trust without a forward evaluation.",
    }
    args.output.write_text(json.dumps(output, indent=2, allow_nan=False) + "\n")
    for row in results:
        metrics = row["actual_displacement_vs_cpu_original_settings"]
        print(row["learning_rate"], row["global_clip_threshold"], metrics["norm"],
              metrics["norm_ratio_to_reference"], metrics["relative_l2_difference"],
              metrics["cosine_to_reference"])


if __name__ == "__main__":
    main()
