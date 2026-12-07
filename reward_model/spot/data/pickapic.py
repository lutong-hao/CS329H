"""Pick-a-Pic v2: metadata loading, cleaning and prompt-level splits (TODO 0.2).

Pipeline (see scripts/prepare_pickapic.py):
  1. Read ONLY the small metadata columns (prompt, labels, ids) of the parquet
     files straight from Hugging Face. No images are downloaded at this stage.
  2. Clean: drop unlabeled pairs, ties, identical image pairs, empty prompts, duplicates.
  3. Reserve the held-out evaluation prompts (from the official ``test_unique`` split)
     and remove every official val/test prompt from the training pool.
  4. Split the pool BY PROMPT into train/val/test so no prompt appears in two splits.
  5. Randomly swap A/B per pair (the raw data prefers image 0 roughly 2:1).

Images are fetched later, only for the selected pairs (scripts/fetch_pickapic_images.py).
"""

from __future__ import annotations

import io
import re
from concurrent.futures import ThreadPoolExecutor
from typing import Iterable

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

META_COLUMNS = [
    "caption", "label_0", "label_1", "has_label", "are_different",
    "image_0_uid", "image_1_uid", "model_0", "model_1", "user_id", "ranking_id",
]
IMAGE_COLUMNS = ["jpg_0", "jpg_1"]
SPLITS = ("train", "validation", "test", "validation_unique", "test_unique")
_SHARD = re.compile(r"^(.+?)-\d+-of-\d+")


# --------------------------------------------------------------------------- #
# Remote access
# --------------------------------------------------------------------------- #
def _hf():
    """Return (HfApi, HfFileSystem); imported lazily so importing this module needs no hub client."""
    from huggingface_hub import HfApi, HfFileSystem

    return HfApi(), HfFileSystem()


def list_split_files(repo: str) -> dict[str, list[str]]:
    """Map split name -> sorted parquet paths (relative to the repo)."""
    api, _ = _hf()
    files: dict[str, list[str]] = {s: [] for s in SPLITS}
    for f in api.dataset_info(repo).siblings:
        name = f.rfilename
        if not name.endswith(".parquet"):
            continue
        # e.g. "data/test_unique-00000-of-00001-<hash>.parquet" -> "test_unique"
        m = _SHARD.match(name.split("/")[-1])
        if m and m.group(1) in files:
            files[m.group(1)].append(name)
    return {s: sorted(v) for s, v in files.items()}


def read_metadata_file(repo: str, path: str) -> pd.DataFrame:
    """Read the metadata columns of one parquet file (no images)."""
    _, fs = _hf()
    # Small read-ahead: the metadata columns are tiny pieces between large image
    # chunks, and the default 5 MB read-ahead downloads ~100 MB per file (4x slower).
    with fs.open(f"datasets/{repo}/{path}", block_size=64 * 1024) as fh:
        df = pq.ParquetFile(fh).read(columns=META_COLUMNS).to_pandas()
    df["source_file"] = path
    df["row_idx"] = np.arange(len(df), dtype=np.int64)
    return df


def _jpeg_ok(b: bytes | None) -> bool:
    """True if the bytes are non-empty and decode as a valid image."""
    if not b:
        return False
    try:
        from PIL import Image

        with Image.open(io.BytesIO(b)) as im:
            im.verify()
        return True
    except Exception:  # noqa: BLE001
        return False


def fetch_pair_images(repo: str, path: str, want: pd.DataFrame) -> tuple[list[int], list[bytes], list[bytes], list[dict]]:
    """Download JPEG bytes for the wanted pairs of ONE parquet file.

    ``want`` needs columns pair_id, row_idx, swapped (from pairs.parquet).
    Only the 100-row chunks (row groups) that contain wanted rows are downloaded.
    Returns (pair_ids, jpg_a, jpg_b, bad) with A/B already swapped to match
    pairs.parquet; ``bad`` lists pairs whose images failed to decode.
    """
    _, fs = _hf()
    with fs.open(f"datasets/{repo}/{path}", block_size=8 * 2**20) as fh:
        pf = pq.ParquetFile(fh)
        sizes = [pf.metadata.row_group(i).num_rows for i in range(pf.metadata.num_row_groups)]
        starts = np.concatenate([[0], np.cumsum(sizes)[:-1]])
        rows = want["row_idx"].to_numpy()
        # row group holding each wanted row: the last group whose start is <= row
        group_of = np.searchsorted(starts, rows, side="right") - 1
        groups = sorted(set(group_of.tolist()))
        tbl = pf.read_row_groups(groups, columns=IMAGE_COLUMNS)

    # Position of each wanted row inside the concatenated row groups we read.
    base = dict(zip(groups, np.concatenate([[0], np.cumsum([sizes[g] for g in groups])[:-1]])))
    local = [int(base[g] + r - starts[g]) for g, r in zip(group_of, rows)]
    jpg0, jpg1 = tbl.column("jpg_0").to_pylist(), tbl.column("jpg_1").to_pylist()

    def raw(x):
        return x["bytes"] if isinstance(x, dict) else x

    ids, out_a, out_b, bad = [], [], [], []
    for (pid, r, swapped), li in zip(want[["pair_id", "row_idx", "swapped"]].itertuples(index=False), local):
        b0, b1 = raw(jpg0[li]), raw(jpg1[li])
        a, b = (b1, b0) if swapped else (b0, b1)
        if _jpeg_ok(a) and _jpeg_ok(b):
            ids.append(int(pid)); out_a.append(a); out_b.append(b)
        else:
            bad.append({"pair_id": int(pid), "source_file": path, "row_idx": int(r)})
    return ids, out_a, out_b, bad


def read_metadata(repo: str, paths: Iterable[str], workers: int = 16) -> pd.DataFrame:
    """Read the metadata of many parquet files in parallel threads; returns one concatenated DataFrame."""
    paths = list(paths)
    if not paths:
        return pd.DataFrame(columns=META_COLUMNS + ["source_file", "row_idx"])
    with ThreadPoolExecutor(max_workers=workers) as ex:
        parts = list(ex.map(lambda p: read_metadata_file(repo, p), paths))
    return pd.concat(parts, ignore_index=True)


# --------------------------------------------------------------------------- #
# Cleaning
# --------------------------------------------------------------------------- #
_WS = re.compile(r"\s+")


def normalize_prompt(text: str) -> str:
    """Key used to group pairs by prompt: lowercase, trimmed, single spaces."""
    return _WS.sub(" ", str(text)).strip().lower()


def clean_pairs(df: pd.DataFrame, drop_ties: bool = True) -> tuple[pd.DataFrame, dict[str, int]]:
    """Return cleaned pairs plus a count of how many rows each rule removed.

    Output has a ``label`` column: 1.0 if image_0 won, 0.0 if image_1 won
    (0.5 for ties when ``drop_ties=False``).
    """
    stats = {"input": len(df)}
    out = df.copy()

    def drop(mask: pd.Series, reason: str) -> None:
        nonlocal out
        stats[reason] = int((~mask).sum())
        out = out[mask]

    out["prompt_key"] = out["caption"].fillna("").map(normalize_prompt)
    drop(out["prompt_key"] != "", "empty_prompt")
    drop(out["are_different"].fillna(False).astype(bool), "identical_images")
    drop(out["image_0_uid"] != out["image_1_uid"], "same_uid")

    if drop_ties:
        drop(out["label_0"] != 0.5, "tie")
    allowed = [0.0, 1.0] if drop_ties else [0.0, 0.5, 1.0]
    valid_label = out["label_0"].isin(allowed)
    valid_label &= (out["label_0"] + out["label_1"]).round(6) == 1.0
    drop(valid_label, "bad_label")

    # Same prompt + same two images (in either order) counts as a duplicate.
    uid_lo = out[["image_0_uid", "image_1_uid"]].min(axis=1)
    uid_hi = out[["image_0_uid", "image_1_uid"]].max(axis=1)
    dup = pd.DataFrame({"k": out["prompt_key"], "a": uid_lo, "b": uid_hi}).duplicated()
    drop(~dup, "duplicate")

    out = out.assign(label=out["label_0"].astype(float)).reset_index(drop=True)
    stats["output"] = len(out)
    return out, stats


# --------------------------------------------------------------------------- #
# Splitting
# --------------------------------------------------------------------------- #
def choose_heldout_prompts(heldout_source: pd.DataFrame, n: int, seed: int) -> pd.DataFrame:
    """Pick ``n`` distinct prompts (from official test_unique) for the final
    distillation evaluation. The reward model must never see these."""
    src = heldout_source.assign(prompt_key=heldout_source["caption"].fillna("").map(normalize_prompt))
    src = src[src["prompt_key"] != ""].drop_duplicates("prompt_key")
    if len(src) < n:
        raise ValueError(f"only {len(src)} distinct held-out prompts available, need {n}")
    picked = src.sample(n=n, random_state=seed)
    return picked[["caption", "prompt_key"]].reset_index(drop=True)


def split_by_prompt(
    pairs: pd.DataFrame,
    fractions: dict[str, float],
    seed: int,
    exclude_prompt_keys: Iterable[str] = (),
    max_pairs: int | None = None,
) -> pd.DataFrame:
    """Assign each pair to a split so that every prompt lives in exactly one split.

    Prompts in ``exclude_prompt_keys`` are removed first. If ``max_pairs`` is
    given, whole prompts are kept (in random order) until that many pairs.
    """
    if abs(sum(fractions.values()) - 1.0) > 1e-6:
        raise ValueError(f"split fractions must sum to 1, got {fractions}")
    excluded = set(exclude_prompt_keys)
    pool = pairs[~pairs["prompt_key"].isin(excluded)]

    rng = np.random.default_rng(seed)
    counts = pool.groupby("prompt_key").size()
    keys = counts.index.to_numpy()
    keys = keys[rng.permutation(len(keys))]
    if max_pairs is not None:
        cum = counts.loc[keys].cumsum().to_numpy()
        # +1 keeps the prompt that crosses max_pairs, so whole prompts give >= max_pairs pairs
        keys = keys[: int(np.searchsorted(cum, max_pairs) + 1)]

    # Cut the shuffled prompt list by cumulative PAIR count so fractions hold for pairs.
    cum = counts.loc[keys].cumsum().to_numpy() / counts.loc[keys].sum()
    names, bounds = list(fractions), np.cumsum(list(fractions.values()))
    which = np.minimum(np.searchsorted(bounds, cum, side="left"), len(names) - 1)
    assignment = dict(zip(keys, (names[i] for i in which)))

    out = pool[pool["prompt_key"].isin(assignment)].copy()
    out["split"] = out["prompt_key"].map(assignment)
    return out.reset_index(drop=True)


def randomize_order(pairs: pd.DataFrame, seed: int) -> pd.DataFrame:
    """Turn (image_0, image_1, label_0) into (a, b, label) with A/B randomly swapped.

    ``swapped`` records which raw image became A, so the image fetcher can map back.
    """
    rng = np.random.default_rng(seed)
    swap = rng.random(len(pairs)) < 0.5
    p = pairs
    out = pd.DataFrame({
        "pair_id": np.arange(len(p), dtype=np.int64),
        "split": p["split"].to_numpy(),
        "prompt": p["caption"].to_numpy(),
        "prompt_key": p["prompt_key"].to_numpy(),
        "uid_a": np.where(swap, p["image_1_uid"], p["image_0_uid"]),
        "uid_b": np.where(swap, p["image_0_uid"], p["image_1_uid"]),
        "model_a": np.where(swap, p["model_1"], p["model_0"]),
        "model_b": np.where(swap, p["model_0"], p["model_1"]),
        "label": np.where(swap, 1.0 - p["label"], p["label"]),  # 1.0 = A preferred
        "swapped": swap,
        "user_id": p["user_id"].to_numpy(),
        "ranking_id": p["ranking_id"].to_numpy(),
        "source_file": p["source_file"].to_numpy(),
        "row_idx": p["row_idx"].to_numpy(),
    })
    return out


def select_source_files(pairs: pd.DataFrame, max_pairs: int, seed: int) -> set[str]:
    """Source parquet files of the seeded ``--max-pairs`` subset (whole files, so downloads stay efficient).

    Files are visited in a seeded random order and taken until they cover at least ``max_pairs`` pairs,
    so a larger ``max_pairs`` always gives a superset of a smaller one. With seed 0 and 30,000 this is the
    39-file, 30,570-pair pilot subset used by the early experiments.
    """
    counts = pairs.groupby("source_file").size().sort_index()
    order = counts.index[np.random.default_rng(seed).permutation(len(counts))]
    # fewest files (in that order) whose cumulative pair count reaches max_pairs
    n_files = int(np.searchsorted(counts.loc[order].cumsum().to_numpy(), max_pairs) + 1)
    return set(order[:n_files])
