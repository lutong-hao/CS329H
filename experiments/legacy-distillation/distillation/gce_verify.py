"""Post-run checks for the tiny GCE trial; run after all stages complete."""
import argparse
import json
from pathlib import Path

import torch
from safetensors.torch import load_file


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("output/distillation/gce_smoke"))
    args = parser.parse_args()
    bank = torch.load(args.root / "geometry.pt", map_location="cpu", weights_only=True)
    g = bank["gradients"].flatten(0, 1).double()
    reconstructed = g.T @ g / len(g)
    torch.testing.assert_close(bank["H"], reconstructed, rtol=1e-6, atol=1e-9)
    torch.testing.assert_close(bank["U"].T @ bank["U"], torch.eye(bank["U"].shape[1]),
                               rtol=1e-5, atol=1e-5)
    rows = [json.loads(s) for s in (args.root / "train.jsonl").read_text().splitlines()]
    if len(rows) != 2 or any(not 0 < r["grad_norm"] < float("inf") for r in rows):
        raise AssertionError("Expected two finite nonzero gradient updates")
    for r in rows:
        for key in ("loss", "transport", "preservation"):
            if not torch.isfinite(torch.tensor(r[key])):
                raise AssertionError(f"Non-finite {key}")
    first = load_file(str(args.root / "checkpoint-000001/pytorch_lora_weights.safetensors"))
    last = load_file(str(args.root / "checkpoint-000002/pytorch_lora_weights.safetensors"))
    delta = sum(float((last[k].float() - first[k].float()).square().sum()) for k in first)
    if not delta > 0:
        raise AssertionError("Adapter did not change between checkpoints")
    from PIL import Image
    for name in ("original", "adapted"):
        with Image.open(args.root / "preview" / f"{name}.png") as im:
            im.verify()
    report = {
        "status": "passed", "H_shape": list(bank["H"].shape),
        "H_reconstruction_max_error": float((bank["H"] - reconstructed).abs().max()),
        "gradient_steps": 8, "updates": len(rows), "adapter_squared_change": delta,
        "training": rows, "scope": "Wiring/memory/checkpoint check only; not a quality evaluation",
    }
    (args.root / "verification.json").write_text(json.dumps(report, indent=2) + "\n")
    print("DISTILLATION_CHECK " + json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
