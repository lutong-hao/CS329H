"""Cut the 30,570-pair pilot subset out of the full cached CLIP features (no re-download).

    uv run python scripts/make_feature_subset.py                       # -> data/features/pickapic_30k

Several early experiments (train_reward.py, subspace_analysis.py, structure_tests.py,
bilinear_heads.py, explain_figs.py, and the "our judge" controls in pickscore_geometry.py and
discriminative_geometry.py) ran when only part of the features existed. That part is exactly what
`extract_clip_features.py --max-pairs 30000` selects: whole source files in a seeded order until at
least 30,000 pairs are covered (39 files, 30,570 pairs: 24,337 train / 3,157 val / 3,076 test).
This script applies the same selection (spot.data.pickapic.select_source_files) to the full
feature directory, so those numbers can be reproduced without extracting features twice.

Writes image_features.npz, text_features.npz and pairs.parquet to --out, in the same format as
extract_clip_features.py, so every script that takes a features directory can read it.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from spot.data.pickapic import select_source_files  # noqa: E402
from spot.utils.config import load_config, resolve  # noqa: E402


def main() -> None:
    """Filter the full features to the seeded --max-pairs subset and save them to --out."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--features", default="data/features/pickapic", help="full feature directory")
    ap.add_argument("--max-pairs", type=int, default=30000, help="same meaning as in extract_clip_features.py")
    ap.add_argument("--out", default="data/features/pickapic_30k")
    args = ap.parse_args()

    cfg = load_config()
    src, out = resolve(args.features), resolve(args.out)
    for name in ("image_features.npz", "text_features.npz", "pairs.parquet"):
        if not (src / name).exists():
            sys.exit(f"error: {src / name} not found. Run scripts/extract_clip_features.py first "
                     "(see README, step 2).")

    pairs = pd.read_parquet(src / "pairs.parquet")
    files = select_source_files(pairs, args.max_pairs, cfg["seed"])
    keep = pairs[pairs["source_file"].isin(files)]

    img = np.load(src / "image_features.npz")
    mask = pd.Index(keep["pair_id"]).get_indexer(img["pair_id"]) >= 0
    if mask.sum() != len(keep):
        sys.exit(f"error: features cover {mask.sum():,} of the {len(keep):,} selected pairs; "
                 "finish extract_clip_features.py before cutting a subset.")
    txt = np.load(src / "text_features.npz")
    # hash lookup: np.isin on string/object arrays falls back to a very slow pairwise comparison
    t_mask = pd.Series(txt["prompt_key"]).isin(set(keep["prompt_key"])).to_numpy()

    out.mkdir(parents=True, exist_ok=True)
    np.savez(out / "image_features.npz", pair_id=img["pair_id"][mask], f_a=img["f_a"][mask], f_b=img["f_b"][mask])
    np.savez(out / "text_features.npz", prompt_key=txt["prompt_key"][t_mask], feats=txt["feats"][t_mask])
    keep.to_parquet(out / "pairs.parquet", index=False)
    summary = {"source": str(src), "max_pairs": args.max_pairs, "seed": cfg["seed"], "source_files": len(files),
               "pairs": int(len(keep)), "pairs_per_split": keep["split"].value_counts().to_dict()}
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
