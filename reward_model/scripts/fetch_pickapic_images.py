"""Download and verify images for the selected Pick-a-Pic pairs (TODO 0.2).

Run AFTER prepare_pickapic.py. For the full ~100k-pair subset this needs ~50–60 GB,
so run it on the GPU cluster; on a laptop use --limit for a small test.

    uv run python scripts/fetch_pickapic_images.py --limit 200          # quick local test
    uv run python scripts/fetch_pickapic_images.py                      # everything (cluster)

Only the 100-row chunks ("row groups") of each parquet file that contain our pairs
are downloaded. Output, in <data_dir>/images/:
    shard-XXXXX.parquet  columns: pair_id, jpg_a, jpg_b (raw JPEG bytes, already A/B-swapped)
    bad_pairs.parquet    pairs whose image could not be decoded (drop these later)
Re-running skips source files that are already done, so it can resume after a crash.
"""

from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from spot.data.pickapic import fetch_pair_images  # noqa: E402
from spot.utils import load_config  # noqa: E402
from spot.utils.config import REPO_ROOT  # noqa: E402


def fetch_file(repo: str, path: str, want: pd.DataFrame) -> tuple[pa.Table, list[dict]]:
    """Fetch the wanted pairs from one source parquet file.

    Returns a (pair_id, jpg_a, jpg_b) Arrow table and a list of records for pairs that failed to decode.
    """
    ids, jpg_a, jpg_b, bad = fetch_pair_images(repo, path, want)
    table = pa.table({"pair_id": pa.array(ids, pa.int64()),
                      "jpg_a": pa.array(jpg_a, pa.binary()), "jpg_b": pa.array(jpg_b, pa.binary())})
    return table, bad


def main() -> None:
    """Download images for every not-yet-done source file in parallel, writing one shard per file."""
    cfg = load_config()
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=cfg["data"]["out_dir"], help="folder with pairs.parquet")
    ap.add_argument("--limit", type=int, default=None, help="only fetch this many pairs (for testing)")
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    data_dir = Path(args.data_dir)
    data_dir = data_dir if data_dir.is_absolute() else REPO_ROOT / data_dir
    img_dir = data_dir / "images"
    img_dir.mkdir(parents=True, exist_ok=True)
    repo = cfg["data"]["pickapic_repo"]

    pairs = pd.read_parquet(data_dir / "pairs.parquet")
    if args.limit:
        # Take neighbouring rows so a test touches only a few 100-row chunks (~60 MB each),
        # instead of a random sample that would pull a chunk per pair.
        pairs = pairs.sort_values(["source_file", "row_idx"]).head(args.limit)

    done_file = img_dir / "done_files.json"
    done = set(json.loads(done_file.read_text())) if done_file.exists() else set()
    todo = [(f, g) for f, g in pairs.groupby("source_file") if f not in done]
    print(f"{len(pairs)} pairs across {pairs['source_file'].nunique()} source files; {len(todo)} files to fetch")

    # continue shard numbering after shards written by earlier runs
    shard_id = len(list(img_dir.glob("shard-*.parquet")))
    bad_all: list[dict] = []
    bad_file = img_dir / "bad_pairs.parquet"
    if bad_file.exists():
        bad_all = pd.read_parquet(bad_file).to_dict("records")
    n_ok = 0
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futures = {ex.submit(fetch_file, repo, f, g): f for f, g in todo}
        for i, fut in enumerate(as_completed(futures), 1):
            f = futures[fut]
            try:
                table, bad = fut.result()
            except Exception as e:  # noqa: BLE001
                print(f"  ! {f}: {e!r} (will retry on next run)")
                continue
            pq.write_table(table, img_dir / f"shard-{shard_id:05d}.parquet")
            shard_id += 1
            n_ok += table.num_rows
            bad_all.extend(bad)
            done.add(f)
            done_file.write_text(json.dumps(sorted(done)))
            if bad_all:
                pd.DataFrame(bad_all).to_parquet(bad_file, index=False)
            print(f"  [{i}/{len(todo)}] {f.split('/')[-1][:24]}: {table.num_rows} ok, {len(bad)} bad")

    print(f"\nfetched {n_ok} pairs this run; {len(bad_all)} bad pairs total -> {img_dir}")


if __name__ == "__main__":
    main()
