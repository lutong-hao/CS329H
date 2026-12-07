"""Is PickScore's edge its bigger backbone or its fine-tuning? Frozen CLIP-L vs. frozen CLIP-H heads.

    uv run python scripts/frozen_backbone_heads.py --images data/images/pickapic          # both phases
    uv run python scripts/frozen_backbone_heads.py --images data/images/pickapic --phase extract
    uv run python scripts/frozen_backbone_heads.py --phase train

PickScore differs from our judges in two ways at once: a bigger backbone (CLIP-H, LAION-2B) and
full fine-tuning. This script changes only the backbone. It trains the same heads as
scripts/judge_scaling.py on frozen features from

  clip_l  OpenAI CLIP ViT-L/14 (our judges; features already cached in data/features/pickapic)
  clip_h  LAION CLIP ViT-H/14 laion2b_s32b_b79k, the public model PickScore was fine-tuned from
          (NOT PickScore's weights, which already learned preferences)

on exactly the same pairs: the Pick-a-Pic pairs whose JPEGs were saved by
extract_clip_features.py --save-images (about 69k of the 100k; same prompt-level split).

Phase "extract" encodes those JPEGs with CLIP-H once, in fp16 on MPS/CUDA (cosine >= 0.9997 to
fp32), one resumable shard per image file in data/features/pickapic_cliph/shards/. About 3.6
images/s on an Apple M3, so ~11 h for all 69k pairs. Each image file holds a random sample of pairs
from all three splits, so phase "train" can run on whatever shards exist: it uses only pairs with
CLIP-H features, for both backbones. It fits linear / MLP / bilinear-r64 heads x 3 seeds per
backbone (minutes) and reports accuracy on the shared test pairs and on the 318 validation_unique
pairs (PickScore: 73.6%). Writes outputs/frozen_backbones/results.{json,md}.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from spot.features.clip import ClipEncoder  # noqa: E402
from spot.reward.model import build_head  # noqa: E402
from spot.reward.train import evaluate, train_head  # noqa: E402
from spot.utils import get_device, load_config, set_seed  # noqa: E402
from spot.utils.config import REPO_ROOT  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from judge_scaling import HEADS, SEEDS, acc  # noqa: E402
from pickscore_geometry import load_val_pairs  # noqa: E402

CLIP_H = ("ViT-H-14", "laion2b_s32b_b79k")
FEAT_L = REPO_ROOT / "data/features/pickapic"
FEAT_H = REPO_ROOT / "data/features/pickapic_cliph"
OUT = REPO_ROOT / "outputs/frozen_backbones"


class HalfClip(ClipEncoder):
    """ClipEncoder in fp16 on MPS/CUDA. CLIP-H in fp32 runs at ~1.9 images/s on an M3; fp16 at ~3.6."""

    def __init__(self, *a, **k):
        """Build the base encoder, then cast weights to fp16 on GPU devices (autocast is no longer needed)."""
        super().__init__(*a, **k)
        if self.device.type in ("mps", "cuda"):
            self.model = self.model.half()
            self._autocast = False

    def _run(self, fn, x: torch.Tensor) -> np.ndarray:
        """Apply an encode fn to x, casting float inputs (pixels, not tokens) to fp16 on GPU; returns float16 numpy."""
        if x.is_floating_point() and self.device.type in ("mps", "cuda"):
            x = x.half()
        with torch.no_grad():
            return fn(x.to(self.device)).float().cpu().numpy().astype(np.float16)


def save_npz(path: Path, **arrays) -> None:
    """Write to a temp file then rename, so a crash never leaves a half-written file that looks done."""
    tmp = path.with_name(path.name + ".tmp.npz")
    np.savez(tmp, **arrays)
    os.replace(tmp, path)


def extract(images: Path, batch_size: int) -> None:
    """Encode every saved image parquet with CLIP-H into one feature shard per file, skipping shards already written."""
    files = sorted(glob.glob(str(images / "*.parquet")))
    assert files, f"no image parquets in {images}"
    (FEAT_H / "shards").mkdir(parents=True, exist_ok=True)
    enc = HalfClip(*CLIP_H, get_device(), batch_size)
    pool = ThreadPoolExecutor(8)
    t0, done = time.time(), 0
    for i, f in enumerate(files):
        shard = FEAT_H / "shards" / (Path(f).stem + ".npz")
        if shard.exists():
            continue
        t = pq.read_table(f).to_pandas()
        fab = enc.encode_jpegs(list(t["jpg_a"]) + list(t["jpg_b"]), pool)
        n = len(t)
        save_npz(shard, pair_id=t["pair_id"].to_numpy(np.int64), f_a=fab[:n], f_b=fab[n:])
        done += n
        rate = done / (time.time() - t0)
        print(f"[{i + 1}/{len(files)}] {Path(f).stem[:20]}: {n} pairs, {rate:.1f} pairs/s", flush=True)

    print(f"extraction done: {len(files)} files ({(time.time() - t0) / 60:.0f} min this run)", flush=True)


def merge_cliph(enc: ClipEncoder, pairs: pd.DataFrame) -> np.ndarray:
    """Merge finished CLIP-H shards and encode their prompts. Returns the pair_ids covered."""
    paths = [s for s in sorted((FEAT_H / "shards").glob("*.npz")) if ".tmp." not in s.name]
    assert paths, "no CLIP-H shards yet: run --phase extract first"
    summary = FEAT_H / "summary.json"
    if summary.exists() and json.loads(summary.read_text())["shards"] == len(paths):
        print("CLIP-H features already merged for all current shards", flush=True)
        return np.sort(np.load(FEAT_H / "image_features.npz")["pair_id"])
    shards = [np.load(s) for s in paths]
    ids = np.concatenate([s["pair_id"] for s in shards])
    save_npz(FEAT_H / "image_features.npz", pair_id=ids,
             f_a=np.concatenate([s["f_a"] for s in shards]), f_b=np.concatenate([s["f_b"] for s in shards]))
    prompts = pairs[pairs["pair_id"].isin(set(ids))].drop_duplicates("prompt_key")
    save_npz(FEAT_H / "text_features.npz", prompt_key=prompts["prompt_key"].to_numpy(str),
             feats=enc.encode_texts(list(prompts["prompt"])))
    (FEAT_H / "summary.json").write_text(json.dumps(
        {"model": CLIP_H, "dtype": "fp16 model on MPS/CUDA", "shards": len(shards), "pairs": int(len(ids)),
         "prompts": int(len(prompts))}, indent=2))
    print(f"CLIP-H features: {len(shards)} shards, {len(ids)} pairs, {len(prompts)} prompts", flush=True)
    return np.sort(ids)


def load_splits(feat_dir: Path, keep_ids: np.ndarray, pairs: pd.DataFrame) -> dict:
    """Load cached features for keep_ids from feat_dir, split by pairs["split"].

    Returns {split: (f_a, f_b, f_t, y)} float32 tensors, so both backbones see exactly the same pairs.
    """
    img = np.load(feat_dir / "image_features.npz")
    txt = np.load(feat_dir / "text_features.npz")
    pos = {k: i for i, k in enumerate(img["pair_id"])}
    rows = np.array([pos[k] for k in keep_ids])
    tpos = {k: i for i, k in enumerate(txt["prompt_key"])}
    p = pairs.set_index("pair_id").loc[keep_ids]
    trow = np.array([tpos[k] for k in p["prompt_key"]])
    f_a = torch.from_numpy(img["f_a"][rows].astype(np.float32))
    f_b = torch.from_numpy(img["f_b"][rows].astype(np.float32))
    f_t = torch.from_numpy(txt["feats"][trow].astype(np.float32))
    y = torch.from_numpy(p["label"].to_numpy(np.float32))
    out = {}
    for s in ("train", "val", "test"):
        m = torch.from_numpy((p["split"] == s).to_numpy())
        out[s] = (f_a[m], f_b[m], f_t[m], y[m])
    return out


def encode_val(enc: ClipEncoder, val: pd.DataFrame) -> tuple:
    """Encode the validation_unique pairs; returns (f_0, f_1, f_txt, y) float32 tensors, y = 1 when image 0 won."""
    return (torch.from_numpy(enc.encode_jpegs(list(val["jpg_0"])).astype(np.float32)),
            torch.from_numpy(enc.encode_jpegs(list(val["jpg_1"])).astype(np.float32)),
            torch.from_numpy(enc.encode_texts(list(val["caption"])).astype(np.float32)),
            torch.from_numpy((val["label_0"] == 1.0).to_numpy(np.float32)))


def train() -> None:
    """Train every head over SEEDS on CLIP-L and CLIP-H features of the same pairs; write results.json/.md."""
    cfg = load_config()
    rc = dict(cfg["reward"])
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    pairs = pd.read_parquet(FEAT_L / "pairs.parquet")
    val = load_val_pairs()
    device = get_device()
    keep = merge_cliph(HalfClip(*CLIP_H, device, batch_size=32), pairs)  # pairs with CLIP-H features
    backbones = {"clip_l": (FEAT_L, (cfg["clip"]["model"], cfg["clip"]["pretrained"])), "clip_h": (FEAT_H, CLIP_H)}

    res: dict = {"n_pairs": int(len(keep)), "n_val_unique": len(val), "backbones": {}}
    for bname, (fdir, model) in backbones.items():
        splits = load_splits(fdir, keep, pairs)
        dim = int(splits["train"][0].shape[1])
        enc = (HalfClip if bname == "clip_h" else ClipEncoder)(*model, device, batch_size=32)
        vu = encode_val(enc, val)
        del enc
        sizes = {s: len(v[3]) for s, v in splits.items()}
        print(f"{bname}: dim {dim}, pairs per split {sizes} ({time.time() - t0:.0f}s)", flush=True)
        clip = build_head("clip_score", dim)
        b = {"model": list(model), "dim": dim, "split_sizes": sizes,
             "clip_score": {"test_acc": evaluate(clip, splits["test"], n_boot=0)["accuracy"],
                            "val_unique_acc": acc(clip, *vu)},
             "heads": {}}
        for name, spec in HEADS:
            rows = []
            for s in SEEDS:
                set_seed(s)
                m, info = train_head(build_head(dim=dim, **spec), splits, rc, s, log=lambda _: None)
                rows.append({"seed": s, "test_acc": evaluate(m, splits["test"], n_boot=0)["accuracy"],
                             "val_unique_acc": acc(m, *vu), "epochs": info["epochs"]})
            b["heads"][name] = {"params": sum(p.numel() for p in m.parameters()), "seeds": rows}
            print(f"  {name:13s} test {np.mean([r['test_acc'] for r in rows]):.4f} ± "
                  f"{np.std([r['test_acc'] for r in rows]):.4f}  val_unique "
                  f"{np.mean([r['val_unique_acc'] for r in rows]):.3f}  ({time.time() - t0:.0f}s)", flush=True)
        res["backbones"][bname] = b
        (OUT / "results.json").write_text(json.dumps(res, indent=2))

    def ms(x):
        return f"{100 * np.mean(x):.1f} ± {100 * np.std(x):.1f}"

    nt = res["backbones"]["clip_l"]["split_sizes"]
    L = [f"Frozen-backbone judges on the same {res['n_pairs']:,} Pick-a-Pic v2 pairs "
         f"({nt['train']:,} train / {nt['val']:,} val / {nt['test']:,} test, split by prompt). "
         f"val_unique = the {len(val)} official validation_unique pairs (PickScore, fine-tuned CLIP-H: 73.6%). "
         "3 seeds; mean ± sd.", "",
         "| backbone | head | params | test acc (%) | val_unique acc (%) |", "|---|---|---:|---:|---:|"]
    for bname, b in res["backbones"].items():
        L.append(f"| {bname} | similarity (no training) | 0 | {100 * b['clip_score']['test_acc']:.1f} | "
                 f"{100 * b['clip_score']['val_unique_acc']:.1f} |")
        for name, h in b["heads"].items():
            L.append(f"| {bname} | {name} | {h['params']:,} | {ms([r['test_acc'] for r in h['seeds']])} | "
                     f"{ms([r['val_unique_acc'] for r in h['seeds']])} |")
    L.append(f"\nTotal time {time.time() - t0:.0f}s.")
    (OUT / "results.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


def main() -> None:
    """Parse arguments and run the extract and/or train phase."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", type=Path, help="folder of saved image parquets (extract_clip_features --save-images)")
    ap.add_argument("--phase", choices=["extract", "train", "all"], default="all")
    ap.add_argument("--batch-size", type=int, default=32)
    args = ap.parse_args()
    if args.phase in ("extract", "all"):
        assert args.images, "--images is required for extraction"
        extract(args.images if args.images.is_absolute() else REPO_ROOT / args.images, args.batch_size)
    if args.phase in ("train", "all"):
        train()


if __name__ == "__main__":
    main()
