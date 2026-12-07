"""Sanity-check cached CLIP features and report Baseline 0 (TODO 0.3 / 0.4).

    uv run python scripts/check_features.py --features data/features/pickapic

Checks:
  * shapes / dtype / no NaN or inf
  * an image is more similar to ITS prompt than to a random prompt (should be ~95%+)
  * Baseline 0: how often "higher CLIP image-prompt similarity" picks the human winner
    (no training at all; this is the number the reward model must beat)
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from spot.utils.config import REPO_ROOT  # noqa: E402


def unit(x: np.ndarray) -> np.ndarray:
    """Cast to float32 and L2-normalize each row."""
    x = x.astype(np.float32)
    return x / np.linalg.norm(x, axis=-1, keepdims=True)


def main() -> None:
    """Run the sanity checks and Baseline 0 on cached features, print a JSON report, and exit 1 on failure."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", default="data/features/pickapic")
    args = ap.parse_args()
    d = Path(args.features)
    d = d if d.is_absolute() else REPO_ROOT / d

    img = np.load(d / "image_features.npz")
    txt = np.load(d / "text_features.npz")
    # reorder the pair table to match the row order of the image feature file
    pairs = pd.read_parquet(d / "pairs.parquet").set_index("pair_id").loc[img["pair_id"]]
    key_to_row = {k: i for i, k in enumerate(txt["prompt_key"])}
    t = unit(txt["feats"][[key_to_row[k] for k in pairs["prompt_key"]]])
    a, b = unit(img["f_a"]), unit(img["f_b"])

    finite = all(np.isfinite(x).all() for x in (img["f_a"], img["f_b"], txt["feats"]))
    sim_a, sim_b = (a * t).sum(1), (b * t).sum(1)
    rng = np.random.default_rng(0)
    t_rand = t[rng.permutation(len(t))]
    own_beats_random = float(((a * t).sum(1) > (a * t_rand).sum(1)).mean())

    y = pairs["label"].to_numpy()
    pred = (sim_a > sim_b).astype(float)
    report = {
        "pairs": int(len(pairs)), "dim": int(a.shape[1]), "dtype": str(img["f_a"].dtype),
        "all_finite": bool(finite),
        "image_matches_own_prompt_vs_random": round(own_beats_random, 3),
        "baseline0_clip_score_accuracy": {
            s: round(float((pred[m] == y[m]).mean()), 3)
            for s, m in [("all", np.ones(len(y), bool))] + [(s, (pairs["split"] == s).to_numpy()) for s in ("train", "val", "test")]
            if m.any()
        },
    }
    print(json.dumps(report, indent=2))
    ok = finite and own_beats_random > 0.8
    print("\nOK" if ok else "\nSOMETHING LOOKS WRONG: check the CLIP model name and the A/B mapping")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
