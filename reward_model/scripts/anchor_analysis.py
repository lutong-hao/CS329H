"""Encode the mini anchor bank and run the teacher-advantage check (TODO 0.7).

    uv run python scripts/anchor_analysis.py

1. CLIP-encode data/anchors/{sdxl,sd15}/*.jpg (+ their prompts) -> data/anchors/anchor_features.npz
   (f_img, f_txt, model, prompt_idx). This file is what subspace_analysis.py --anchors-npz reads.
2. 0.7: for each prompt, does our judge (and plain CLIP score) rate SDXL above SD 1.5?
   Reports the all-pairs SDXL win rate (every SDXL image vs. every SD 1.5 image of the same prompt),
   the share of prompts where SDXL's mean score is higher, and a bootstrap CI over prompts.
Writes outputs/anchors/teacher_check.json and .md.
"""

from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from spot.features.clip import ClipEncoder  # noqa: E402
from spot.reward.model import build_head  # noqa: E402
from spot.utils import get_device, load_config  # noqa: E402
from spot.utils.config import REPO_ROOT, require, resolve  # noqa: E402

ANCH = REPO_ROOT / "data/anchors"
OUT = REPO_ROOT / "outputs/anchors"
JUDGES = ("clip_score", "linear", "mlp_medium")


def encode(cfg) -> dict:
    """CLIP-encode the non-black anchor JPEGs and their prompts and save anchor_features.npz.

    Returns f_img and f_txt as (N, D) float16 (one prompt row per image), plus model and prompt_idx (N,).
    """
    prompts = pd.read_parquet(ANCH / "prompts.parquet")
    enc = ClipEncoder.from_config(cfg, get_device(), batch_size=32)
    rows, jpgs = [], []
    for model in ("sdxl", "sd15"):
        meta = json.loads((ANCH / model / "meta.json").read_text())
        for name, m in sorted(meta.items()):
            if m["black"]:
                continue
            rows.append((model, m["prompt_idx"]))
            jpgs.append((ANCH / model / name).read_bytes())
    with ThreadPoolExecutor(4) as pool:
        f_img = enc.encode_jpegs(jpgs, pool)
    f_txt_p = enc.encode_texts(prompts["prompt"].tolist())
    pidx = np.array([r[1] for r in rows])
    # f_txt is indexed by prompt_idx so each image row carries its own prompt feature
    data = {"f_img": np.asarray(f_img, dtype=np.float16), "f_txt": np.asarray(f_txt_p, dtype=np.float16)[pidx],
            "model": np.array([r[0] for r in rows]), "prompt_idx": pidx}
    np.savez(ANCH / "anchor_features.npz", **data)
    return data


def main() -> None:
    """Score every anchor with each judge and write SDXL-vs-SD 1.5 win rates to outputs/anchors."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--anchors", default="data/anchors", help="output folder of generate_anchor_bank.py")
    ap.add_argument("--reward-dir", default="outputs/reward", help="heads from train_reward.py")
    ap.add_argument("--out", default="outputs/anchors")
    args = ap.parse_args()
    global ANCH, OUT
    ANCH, OUT = resolve(args.anchors), resolve(args.out)
    require(ANCH / "prompts.parquet", ANCH / "sdxl" / "meta.json", ANCH / "sd15" / "meta.json",
            hint="run scripts/generate_anchor_bank.py for --model sd15 and --model sdxl first")
    require(*(resolve(args.reward_dir) / f"{j}.pt" for j in JUDGES), hint="run scripts/train_reward.py first")
    cfg = load_config()
    OUT.mkdir(parents=True, exist_ok=True)
    data = encode(cfg)
    f_img = torch.from_numpy(data["f_img"].astype(np.float32))
    f_txt = torch.from_numpy(data["f_txt"].astype(np.float32))
    model, pidx = data["model"], data["prompt_idx"]
    print(f"encoded {len(model)} anchors: {dict(zip(*np.unique(model, return_counts=True)))}")
    res = {}
    rng = np.random.default_rng(0)
    for name in JUDGES:
        ck = torch.load(resolve(args.reward_dir) / f"{name}.pt", weights_only=False)
        h = build_head(dim=ck["dim"], **ck["spec"])
        h.load_state_dict(ck["state_dict"])
        h.eval()
        with torch.no_grad():
            r = h(f_img, f_txt).numpy()
        wins, prompt_win, margins = [], [], []
        for p in np.unique(pidx):
            a, b = r[(pidx == p) & (model == "sdxl")], r[(pidx == p) & (model == "sd15")]
            if len(a) == 0 or len(b) == 0:
                continue
            # broadcast to an (n_sdxl, n_sd15) grid: share of all cross-model image pairs SDXL wins
            wins.append(float((a[:, None] > b[None, :]).mean()))
            prompt_win.append(float(a.mean() > b.mean()))
            margins.append(float(a.mean() - b.mean()))
        wins = np.array(wins)
        # bootstrap over prompts (resample per-prompt win rates with replacement)
        boots = [wins[rng.integers(0, len(wins), len(wins))].mean() for _ in range(2000)]
        # mean SDXL-minus-SD1.5 score margin is reported alongside the win rates
        res[name] = {"n_prompts": len(wins), "sdxl_pairwise_win_rate": float(wins.mean()),
                     "ci95": [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))],
                     "prompts_where_sdxl_mean_higher": float(np.mean(prompt_win)),
                     "mean_margin": float(np.mean(margins))}
        print(name, res[name])
    (OUT / "teacher_check.json").write_text(json.dumps(res, indent=2))
    L = ["| judge | SDXL beats SD 1.5 (all image pairs, same prompt) | 95% CI (over prompts) | prompts where SDXL mean is higher |",
         "|---|---:|---:|---:|"]
    for name, r in res.items():
        L.append(f"| {name} | {r['sdxl_pairwise_win_rate']:.3f} | {r['ci95'][0]:.3f}–{r['ci95'][1]:.3f} | "
                 f"{r['prompts_where_sdxl_mean_higher']:.0%} ({r['n_prompts']} prompts) |")
    (OUT / "teacher_check.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
