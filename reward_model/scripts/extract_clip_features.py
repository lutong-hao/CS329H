"""Stream Pick-a-Pic images straight into CLIP features (TODO 0.2 images + 0.3).

Images are downloaded one parquet file at a time, encoded with the frozen CLIP
model, and thrown away; only features are saved (~300 MB for 100k pairs instead of
~32 GB of images). Safe to stop and re-run at any time: finished files are skipped.

    # laptop smoke test
    uv run python scripts/extract_clip_features.py --pairs data/pickapic_small/pairs.parquet --limit 50

    # Colab / cluster: write straight to Google Drive or shared storage
    python scripts/extract_clip_features.py --out /content/drive/MyDrive/spot/features/pickapic

Output in --out:
    text_features.npz      prompt_key [P], feats [P, 768]       (one row per unique prompt)
    shards/<file>.npz      pair_id, f_a, f_b                     (one per source parquet file)
    image_features.npz     pair_id [N], f_a [N, 768], f_b [N, 768]  (merged when all shards are done)
    bad_pairs.json         pairs whose images could not be decoded
    summary.json           counts, model, timing
All features are float16 and NOT normalized.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from spot.data.pickapic import fetch_pair_images, select_source_files  # noqa: E402
from spot.features.clip import ClipEncoder  # noqa: E402
from spot.utils import get_device, load_config, set_seed  # noqa: E402
from spot.utils.config import resolve  # noqa: E402



def save_npz(path: Path, **arrays) -> None:
    """Write then rename, so a crash never leaves a half-written file that looks done."""
    tmp = path.with_name(path.name + ".tmp.npz")
    np.savez(tmp, **arrays)
    os.replace(tmp, path)


def shard_name(source_file: str) -> str:
    """Shard stem for a source parquet path: its file name up to the first dot."""
    return Path(source_file).name.split(".")[0]  # "train-00005-of-00645-45e..." (unique per file)


def main() -> None:
    """Encode prompts once, then stream each source file's images into a feature shard, and merge when all are done."""
    cfg = load_config()
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", default=str(Path(cfg["data"]["out_dir"]) / "pairs.parquet"))
    ap.add_argument("--out", default=str(Path(cfg["paths"]["features_dir"]) / "pickapic"))
    ap.add_argument("--limit", type=int, default=None, help="only this many neighbouring pairs (quick tests)")
    ap.add_argument("--max-pairs", type=int, default=None,
                    help="random subset: whole source files in a seeded random order until this many pairs. "
                         "Raising it later keeps the files already done, so the subset can grow.")
    ap.add_argument("--download-workers", type=int, default=4, help="files downloaded in parallel")
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--save-images", default=None,
                    help="also keep the JPEG bytes here, one <file>.parquet per source file (pair_id, jpg_a, jpg_b; "
                         "A/B as in pairs.parquet). ~0.3 MB per pair. Needed later to fine-tune a backbone.")
    args = ap.parse_args()

    set_seed(cfg["seed"])
    out = resolve(args.out)
    shards = out / "shards"
    shards.mkdir(parents=True, exist_ok=True)
    img_dir = resolve(args.save_images) if args.save_images else None
    if img_dir is not None:
        img_dir.mkdir(parents=True, exist_ok=True)
    pairs = pd.read_parquet(resolve(args.pairs))
    if args.max_pairs:
        pairs = pairs[pairs["source_file"].isin(select_source_files(pairs, args.max_pairs, cfg["seed"]))]
    if args.limit:
        pairs = pairs.sort_values(["source_file", "row_idx"]).head(args.limit)
    shutil.copy(resolve(args.pairs), out / "pairs.parquet")  # keep features + their pair table together

    device = get_device()
    enc = ClipEncoder.from_config(cfg, device, args.batch_size)
    repo = cfg["data"]["pickapic_repo"]
    print(f"device={device}  CLIP={cfg['clip']['model']}/{cfg['clip']['pretrained']}  dim={enc.dim}")
    t0 = time.time()

    # 1) Text features: one per unique prompt (cheap).
    text_path = out / "text_features.npz"
    if not text_path.exists():
        all_pairs = pd.read_parquet(resolve(args.pairs))
        prompts = all_pairs.drop_duplicates("prompt_key")[["prompt_key", "prompt"]]
        feats = enc.encode_texts(prompts["prompt"].tolist())
        save_npz(text_path, prompt_key=prompts["prompt_key"].to_numpy(dtype=str), feats=feats)
        print(f"text features: {len(prompts)} prompts ({time.time() - t0:.0f}s)")

    # 2) Image features, one shard per source parquet file.
    groups = [(f, g) for f, g in pairs.groupby("source_file") if not (shards / f"{shard_name(f)}.npz").exists()]
    n_files = pairs["source_file"].nunique()
    print(f"{len(pairs)} pairs in {n_files} source files; {len(groups)} files left to do")

    bad_path = out / "bad_pairs.json"
    bad_all = json.loads(bad_path.read_text()) if bad_path.exists() else []
    done_pairs, t_img = 0, time.time()
    with ThreadPoolExecutor(args.download_workers) as dl, ThreadPoolExecutor(8) as decode_pool:
        queue: deque = deque()
        it = iter(groups)

        def refill() -> None:  # keep only a few files in memory at once
            """Submit downloads until download_workers files are queued or no files are left."""
            while len(queue) < args.download_workers:
                nxt = next(it, None)
                if nxt is None:
                    return
                f, g = nxt
                queue.append((f, dl.submit(fetch_pair_images, repo, f, g)))

        refill()
        i = 0
        while queue:
            f, fut = queue.popleft()
            refill()
            i += 1
            try:
                ids, jpg_a, jpg_b, bad = fut.result()
            except Exception as e:  # noqa: BLE001
                print(f"  ! {shard_name(f)}: {e!r} -> will retry on next run")
                continue
            if img_dir is not None:
                tmp = img_dir / f"{shard_name(f)}.tmp.parquet"
                pq.write_table(pa.table({"pair_id": pa.array(ids, pa.int64()), "jpg_a": pa.array(jpg_a, pa.binary()),
                                         "jpg_b": pa.array(jpg_b, pa.binary())}), tmp)
                os.replace(tmp, img_dir / f"{shard_name(f)}.parquet")
            # encode A and B images in one call, then split back by position
            f_ab = enc.encode_jpegs(jpg_a + jpg_b, decode_pool)
            save_npz(shards / f"{shard_name(f)}.npz", pair_id=np.asarray(ids, np.int64),
                     f_a=f_ab[: len(ids)], f_b=f_ab[len(ids):])
            if bad:
                bad_all.extend(bad)
                bad_path.write_text(json.dumps(bad_all))
            done_pairs += len(ids)
            rate = done_pairs / max(time.time() - t_img, 1e-6)
            left = (len(pairs) - done_pairs) / max(rate, 1e-6) if len(groups) else 0
            print(f"  [{i}/{len(groups)}] {shard_name(f)[:22]}: {len(ids)} ok, {len(bad)} bad "
                  f"| {rate:.0f} pairs/s, ~{left / 60:.0f} min left")

    # 3) Merge if every file is done.
    expected = {shard_name(f) for f in pairs["source_file"].unique()}
    have = {p.stem for p in shards.glob("*.npz") if not p.name.endswith(".tmp.npz")}
    missing = expected - have
    if missing:
        print(f"\n{len(missing)} files still missing (download errors?). Re-run to finish.")
        sys.exit(1)

    parts = [np.load(shards / f"{s}.npz") for s in sorted(expected)]
    pid = np.concatenate([p["pair_id"] for p in parts])
    # sort by pair_id and drop shard rows outside the current selection (e.g. after --limit / --max-pairs)
    order = np.argsort(pid)
    keep = set(pairs["pair_id"])
    sel = np.array([x in keep for x in pid[order]])
    pid = pid[order][sel]
    f_a = np.concatenate([p["f_a"] for p in parts])[order][sel]
    f_b = np.concatenate([p["f_b"] for p in parts])[order][sel]
    save_npz(out / "image_features.npz", pair_id=pid, f_a=f_a, f_b=f_b)

    summary = {
        "clip": cfg["clip"], "device": str(device), "pairs_requested": len(pairs),
        "pairs_with_features": int(len(pid)), "bad_pairs": len(bad_all),
        "feature_dim": int(f_a.shape[1]), "dtype": str(f_a.dtype),
        "minutes_this_run": round((time.time() - t0) / 60, 1),
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    print("\n" + json.dumps(summary, indent=2))
    print(f"wrote {out / 'image_features.npz'}")


if __name__ == "__main__":
    main()
