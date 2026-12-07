"""Rebuild data/emb_pickscore_fp16.npz and data/emb_cliph_fp16.npz from the reward_model caches (CPU, seconds).

    cd reward_model && uv run python scripts/pickscore_geometry.py --comparison <comparison-standalone.html>
    cd .. && uv run --project reward_model python analysis/pickscore_geometry/make_embeddings.py \
        --cache reward_model/outputs/pickscore

`reward_model/scripts/pickscore_geometry.py` encodes 5,000 Pick-a-Pic train prompts, the 318
validation_unique pairs and Lutong's comparison images with PickScore and with plain CLIP-H, and
caches them as emb_pickscore.npz / emb_clip_h.npz. This script stores them in fp16 with the
labels the analysis needs (layout in common.py):
  val_label_a   True when image A won (from the official validation_unique split, ties and
                identical-image pairs dropped, same filter as reward_model)
  comp_group    prompt index of each comparison image, in order of first appearance
  comp_method   sdxl / sd15 / sft for prompts with all 12 images (the page lists them in that
                column order, 4 rows per prompt); "unknown" otherwise
Both data files are committed, so this is only needed to regenerate them.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

HERE = Path(__file__).resolve().parent
N_TRAIN, N_VAL = 5000, 318
VAL_FILE = "data/validation_unique-00000-of-00001-33ead111845fc9c4.parquet"
LAYOUT_PICKSCORE = ("t: [5000 train prompts | 318 val prompts | 588 comparison-image prompts]; "
                    "v: [318 val image A | 318 val image B | 588 comparison images]; "
                    "unit post-projection PickScore (CLIP-H) embeddings")
LAYOUT_CLIPH = ("Plain LAION CLIP-ViT-H-14 unit embeddings (no preference fine-tuning), same rows as "
                "emb_pickscore_fp16: t = [318 val | 588 comparison] (train prompts omitted), "
                "v = [318 val A | 318 val B | 588 comparison]")


def val_labels() -> np.ndarray:
    """True where image A won, for the 318 non-tie, non-identical validation_unique pairs."""
    from huggingface_hub import hf_hub_download
    p = hf_hub_download("liuhuohuo2/pick-a-pic-v2", VAL_FILE, repo_type="dataset")
    df = pd.read_parquet(p, columns=["label_0", "are_different"])
    df = df[df["are_different"] & df["label_0"].isin([0.0, 1.0])]
    return (df["label_0"] == 1.0).to_numpy()


def comparison_labels(t_comp: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Prompt group per comparison image (order of first appearance) and its method label."""
    _, pid = torch.unique(torch.tensor(t_comp), dim=0, return_inverse=True)
    order: dict[int, int] = {}
    group = np.array([order.setdefault(int(p), len(order)) for p in pid.numpy()])
    method = np.full(len(group), "unknown", dtype="<U7")
    for k in range(len(order)):
        idx = np.where(group == k)[0]
        if len(idx) == 12:
            method[idx] = np.tile(["sdxl", "sd15", "sft"], 4)
    return group, method


def main() -> None:
    """Read the two caches, add labels, and write both fp16 files to --out."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cache", type=Path, default=Path("reward_model/outputs/pickscore"),
                    help="folder with emb_pickscore.npz and emb_clip_h.npz")
    ap.add_argument("--out", type=Path, default=HERE / "data")
    args = ap.parse_args()
    files = [args.cache / "emb_pickscore.npz", args.cache / "emb_clip_h.npz"]
    missing = [str(f) for f in files if not f.exists()]
    if missing:
        sys.exit("error: missing " + ", ".join(missing) + "\n  -> run reward_model/scripts/pickscore_geometry.py "
                 "--comparison <file> first (see this script's docstring).")
    ps, ch = (np.load(f) for f in files)
    group, method = comparison_labels(ps["t"][N_TRAIN + N_VAL:])
    args.out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out / "emb_pickscore_fp16.npz", t=ps["t"].astype(np.float16), v=ps["v"].astype(np.float16),
                        T=ps["T"], val_label_a=val_labels(), comp_group=group, comp_method=method,
                        layout=np.array(LAYOUT_PICKSCORE))
    np.savez_compressed(args.out / "emb_cliph_fp16.npz", t=ch["t"][N_TRAIN:].astype(np.float16),
                        v=ch["v"].astype(np.float16), T=ch["T"], layout=np.array(LAYOUT_CLIPH))
    print("wrote", args.out / "emb_pickscore_fp16.npz", args.out / "emb_cliph_fp16.npz",
          f"({int((method != 'unknown').sum())} labeled comparison images)")


if __name__ == "__main__":
    main()
