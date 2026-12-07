"""Train and compare Bradley–Terry reward heads on cached CLIP features (TODO 0.4).

    uv run python scripts/train_reward.py --features data/features/pickapic

Trains: Baseline 0 (plain CLIP score), linear head, small MLP, medium MLP.
Early-stops each on validation log loss, then reports TEST accuracy and log loss
(with a 95% bootstrap interval on accuracy). Saves to --out:
    <name>.pt        best weights + config (load with torch.load)
    results.json     all numbers
    results.md       the same as a table, ready for the report
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from spot.reward.model import build_head  # noqa: E402
from spot.reward.train import evaluate, load_split_tensors, train_head  # noqa: E402
from spot.utils import load_config, set_seed  # noqa: E402
from spot.utils.config import PILOT_FEATURES, resolve  # noqa: E402

HEADS = [
    ("clip_score", dict(kind="clip_score")),
    ("linear", dict(kind="linear")),
    ("mlp_small", dict(kind="mlp", hidden=[256])),
    ("mlp_medium", dict(kind="mlp", hidden=[512, 256])),
]



def main() -> None:
    """Train each head in HEADS, evaluate on val/test, and save weights, history and result tables."""
    cfg = load_config()
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", default=PILOT_FEATURES,
                    help="CLIP-L features (default: the 30k pilot subset the paper used)")
    ap.add_argument("--out", default="outputs/reward")
    args = ap.parse_args()
    set_seed(cfg["seed"])
    out = resolve(args.out)

    splits, dim, _ = load_split_tensors(resolve(args.features))
    out.mkdir(parents=True, exist_ok=True)
    print("pairs per split:", {s: len(v[3]) for s, v in splits.items()})
    results = {}
    for name, spec in HEADS:
        t0 = time.time()
        print(f"  {name} ...")
        set_seed(cfg["seed"])
        model = build_head(dim=dim, **spec)
        info = {}
        if any(p.requires_grad for p in model.parameters()):  # clip_score has no parameters, so it is only evaluated
            model, info = train_head(model, splits, cfg["reward"], cfg["seed"])
        results[name] = {"spec": spec, "params": sum(p.numel() for p in model.parameters()),
                         "val": evaluate(model, splits["val"]), "test": evaluate(model, splits["test"]),
                         "train_epochs": info.get("epochs", 0), "seconds": round(time.time() - t0, 1)}
        torch.save({"state_dict": model.state_dict(), "spec": spec, "dim": dim, "clip": cfg["clip"]}, out / f"{name}.pt")
        r = results[name]["test"]
        print(f"    test acc {r['accuracy']:.3f} [{r['acc_ci95'][0]:.3f}, {r['acc_ci95'][1]:.3f}]  log loss {r['log_loss']:.4f}")
        (out / f"{name}_history.json").write_text(json.dumps(info.get("history", []), indent=1))

    (out / "results.json").write_text(json.dumps(results, indent=2))
    lines = ["| head | params | test accuracy (95% CI) | test log loss | val accuracy |", "|---|---:|---|---:|---:|"]
    for name, r in results.items():
        t, v = r["test"], r["val"]
        lines.append(f"| {name} | {r['params']:,} | {t['accuracy']:.3f} ({t['acc_ci95'][0]:.3f}–{t['acc_ci95'][1]:.3f}) "
                     f"| {t['log_loss']:.4f} | {v['accuracy']:.3f} |")
    lines.append(f"\nTest pairs: {results['linear']['test']['n']:,}. Chance = 0.500, chance log loss = 0.6931.")
    (out / "results.md").write_text("\n".join(lines) + "\n")
    print("\n" + "\n".join(lines))


if __name__ == "__main__":
    main()
