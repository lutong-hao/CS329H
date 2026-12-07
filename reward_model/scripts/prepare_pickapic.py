"""Build the cleaned, prompt-split Pick-a-Pic pair table (TODO 0.2).

Downloads only prompts/labels/ids (no images), so it runs fine on a laptop:

    uv run python scripts/prepare_pickapic.py                  # full subset from config
    uv run python scripts/prepare_pickapic.py --subset-pairs 2000 --out data/pickapic_small

Writes to <out>/:
    pairs.parquet            one row per pair: split, prompt, uid_a, uid_b, label (1 = A preferred), ...
    heldout_prompts.parquet  200 prompts reserved for final distillation eval
    stats.json               what was removed and why, split sizes, label balance
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from spot.data import pickapic as pp  # noqa: E402
from spot.utils import load_config  # noqa: E402
from spot.utils.config import REPO_ROOT  # noqa: E402


def main() -> None:
    """Read, clean, exclude eval prompts, split by prompt and swap A/B; write pairs, held-out prompts and stats."""
    cfg = load_config()
    dcfg = cfg["data"]
    ap = argparse.ArgumentParser()
    ap.add_argument("--subset-pairs", type=int, default=dcfg["subset_pairs"])
    ap.add_argument("--out", default=dcfg["out_dir"])
    ap.add_argument("--workers", type=int, default=dcfg["metadata_workers"])
    args = ap.parse_args()

    out = Path(args.out)
    out = out if out.is_absolute() else REPO_ROOT / out
    out.mkdir(parents=True, exist_ok=True)
    seed, repo = cfg["seed"], dcfg["pickapic_repo"]
    t0 = time.time()

    files = pp.list_split_files(repo)
    print("parquet files per split:", {k: len(v) for k, v in files.items()})

    # 1) Official eval splits: held-out prompts + prompts to keep out of training.
    eval_meta = pp.read_metadata(
        repo, files["validation"] + files["test"] + files["validation_unique"] + files["test_unique"], args.workers)
    heldout = pp.choose_heldout_prompts(
        eval_meta[eval_meta["source_file"].isin(files["test_unique"])], dcfg["n_heldout_eval_prompts"], seed)
    exclude = set(eval_meta["caption"].fillna("").map(pp.normalize_prompt)) | set(heldout["prompt_key"])
    print(f"held-out prompts: {len(heldout)}; prompts excluded from training pool: {len(exclude)}")

    # 2) Read random train files until we have enough clean pairs (with headroom
    #    for pairs lost to exclusion and to keeping whole prompts).
    rng = np.random.default_rng(seed)
    train_files = [files["train"][i] for i in rng.permutation(len(files["train"]))]
    target = int(args.subset_pairs * 1.15)
    parts, clean_stats, n_clean, used = [], [], 0, 0
    batch = max(args.workers, 1)
    while n_clean < target and used < len(train_files):
        chunk = train_files[used: used + batch]
        used += len(chunk)
        cleaned, st = pp.clean_pairs(pp.read_metadata(repo, chunk, args.workers), drop_ties=dcfg["drop_ties"])
        parts.append(cleaned)
        clean_stats.append(st)
        n_clean += len(cleaned)
        print(f"  read {used}/{len(train_files)} train files -> {n_clean} clean pairs ({time.time() - t0:.0f}s)")

    import pandas as pd

    clean = pd.concat(parts, ignore_index=True)
    # Duplicates can span files, so dedupe once more over everything we read.
    clean, final_dedupe = pp.clean_pairs(clean.drop(columns=["label", "prompt_key"]), drop_ties=dcfg["drop_ties"])  # clean_pairs re-adds these

    # 3) Split by prompt and randomize A/B order.
    split = pp.split_by_prompt(clean, dcfg["split"], seed, exclude_prompt_keys=exclude, max_pairs=args.subset_pairs)
    pairs = pp.randomize_order(split, seed)

    # 4) Sanity checks: no prompt in two splits, none of the held-out prompts used.
    per_prompt = pairs.groupby("prompt_key")["split"].nunique()
    assert (per_prompt == 1).all(), "a prompt appears in more than one split"
    assert not pairs["prompt_key"].isin(heldout["prompt_key"]).any(), "held-out prompt leaked into pairs"

    pairs.to_parquet(out / "pairs.parquet", index=False)
    heldout.to_parquet(out / "heldout_prompts.parquet", index=False)

    removed = {k: sum(s.get(k, 0) for s in clean_stats) for k in clean_stats[0] if k not in ("input", "output")}
    stats = {
        "repo": repo,
        "seed": seed,
        "train_files_read": used,
        "raw_rows_read": sum(s["input"] for s in clean_stats),
        "removed_by_rule": removed,
        "cross_file_duplicates_removed": final_dedupe.get("duplicate", 0),
        "excluded_prompt_pairs": int(clean["prompt_key"].isin(exclude).sum()),
        "pairs": len(pairs),
        "prompts": int(pairs["prompt_key"].nunique()),
        "pairs_per_split": pairs["split"].value_counts().to_dict(),
        "prompts_per_split": pairs.groupby("split")["prompt_key"].nunique().to_dict(),
        "label_mean_after_swap": float(pairs["label"].mean()),
        "raw_image0_win_rate": float(clean["label"].mean()),
        "top_models": pd.concat([pairs["model_a"], pairs["model_b"]]).value_counts().head(10).to_dict(),
        "heldout_prompts": len(heldout),
        "seconds": round(time.time() - t0, 1),
    }
    (out / "stats.json").write_text(json.dumps(stats, indent=2, default=str))
    print(json.dumps(stats, indent=2, default=str))
    print(f"\nwrote {out}/pairs.parquet, heldout_prompts.parquet, stats.json")


if __name__ == "__main__":
    main()
