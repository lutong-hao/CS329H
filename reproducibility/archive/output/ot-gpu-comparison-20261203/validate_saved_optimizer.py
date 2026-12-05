"""Replay completed actual OT Adam steps from saved CPU checkpoints and gradients."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import sys
import torch


def discrepancy(actual, expected):
    a, b = actual.double(), expected.double()
    return {"maximum_absolute_error": float((a-b).abs().max()),
            "relative_l2_error": float((a-b).norm()/b.norm()) if b.norm() else float((a-b).norm())}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    code = Path(__file__).resolve().parents[1] / "gpu-diagnostics-20261203/code"
    sys.path.insert(0, str(code))
    from gpu_ot_comparison import restore, assign_flat, snapshot
    load = lambda path: torch.load(args.source/path, map_location="cpu", weights_only=True)
    components = load("shared-step2-components-parameter-gradients.pt")["vectors"]
    rows = []
    for lam in (0., .001, .01):
        for step in (2, 3):
            label = f"lambda{lam:g}-step{step}"
            expected_path = Path("adapters")/label/"training-state.pt"
            if not (args.source/expected_path).exists():
                continue
            before = load("shared-step1-state.pt" if step == 2 else Path("adapters")/f"lambda{lam:g}-step2"/"training-state.pt")
            expected = load(expected_path)
            params = [torch.nn.Parameter(p.clone()) for p in before["parameters"]]
            optimizer = torch.optim.AdamW(params, lr=1e-5, weight_decay=0)
            restore(params, optimizer, before)
            assert all(torch.equal(p, old) for p, old in zip(params, before["parameters"]))
            assert len(optimizer.state) == len(params)
            assert all(float(state["step"]) == step-1 for state in optimizer.state.values())
            gradient = components[0] + lam*components[1] if step == 2 else load(f"{label}-parameter-gradients.pt")["vectors"][0]
            optimizer.zero_grad(set_to_none=True)
            assign_flat(params, gradient)
            raw = float(torch.nn.utils.clip_grad_norm_(params, 1., error_if_nonfinite=True))
            optimizer.step()
            actual = snapshot(params, optimizer)
            displacement = torch.cat([(a-b).flatten() for a, b in zip(actual["parameters"], before["parameters"])])
            recorded = load(f"{label}-adam-displacement.pt")["delta"]
            metrics = {
                "label": label, "raw_gradient_norm": raw,
                "parameters": discrepancy(torch.cat([p.flatten() for p in actual["parameters"]]), torch.cat([p.flatten() for p in expected["parameters"]])),
                "displacement": discrepancy(displacement, recorded),
            }
            for name in ("exp_avg", "exp_avg_sq"):
                a = torch.cat([state[name].flatten() for state in actual["optimizer"]["state"].values()])
                b = torch.cat([state[name].flatten() for state in expected["optimizer"]["state"].values()])
                metrics[name] = discrepancy(a,b)
            assert all(float(state["step"]) == step for state in actual["optimizer"]["state"].values())
            assert metrics["displacement"]["relative_l2_error"] < 1e-5
            assert metrics["exp_avg"]["relative_l2_error"] < 1e-5
            assert metrics["exp_avg_sq"]["relative_l2_error"] < 1e-5
            rows.append(metrics)
    output = {"scope": __doc__, "torch_version": torch.__version__, "device": "cpu",
              "source": str(args.source.resolve()), "checks": rows,
              "limit": "Validates serialization, parameter ordering, moments, steps, and actual saved Adam update mechanics. GPU model output reproduction is a separate required resume guard."}
    args.output.write_text(json.dumps(output, indent=2, allow_nan=False)+"\n")
    print(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
