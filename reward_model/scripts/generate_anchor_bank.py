"""Mini anchor bank (TODO 0.5 / 0.7): SDXL (teacher) and SD 1.5 (student) images for TRAIN prompts.

    uv run python scripts/generate_anchor_bank.py --model sd15 --n-prompts 50 --per-prompt 4
    uv run python scripts/generate_anchor_bank.py --model sdxl --n-prompts 50 --per-prompt 4

Prompts are drawn (seeded) from the TRAIN split only, never val/test/held-out.
Resumable: images that already exist are skipped. Saves JPEGs plus meta.json under
--out/<model>/. Seed for image j of prompt i = 1000*i + j, the same for both models.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from spot.utils import load_config, get_device  # noqa: E402
from spot.utils.config import REPO_ROOT  # noqa: E402

MODELS = {
    "sdxl": dict(cfg_key="teacher", size=1024, steps=20, guidance=7.0),
    "sd15": dict(cfg_key="student", size=512, steps=20, guidance=7.5),
}


def pick_prompts(pairs_path: Path, n: int, seed: int) -> pd.DataFrame:
    """Sample ``n`` distinct TRAIN prompts of 10-300 characters (seeded); returns prompt_key, prompt."""
    pairs = pd.read_parquet(pairs_path, columns=["split", "prompt", "prompt_key"])
    train = pairs[pairs["split"] == "train"].drop_duplicates("prompt_key")
    train = train[train["prompt"].str.len().between(10, 300)]
    return train.sample(n=n, random_state=seed).reset_index(drop=True)[["prompt_key", "prompt"]]


def load_pipe(name: str, repo: str, device: str, slicing: bool = False):
    """Load the SDXL or SD 1.5 pipeline in fp16 with a DPM++ 2M scheduler, on ``device``."""
    from diffusers import StableDiffusionPipeline, StableDiffusionXLPipeline
    dtype = torch.float16
    if name == "sdxl":
        pipe = StableDiffusionXLPipeline.from_pretrained(repo, torch_dtype=dtype, variant="fp16", use_safetensors=True)
    else:
        pipe = StableDiffusionPipeline.from_pretrained(repo, torch_dtype=dtype, variant="fp16", use_safetensors=True,
                                                       safety_checker=None, requires_safety_checker=False)
    from diffusers import DPMSolverMultistepScheduler
    pipe.scheduler = DPMSolverMultistepScheduler.from_config(pipe.scheduler.config)  # DPM++ 2M, 20 steps
    pipe.set_progress_bar_config(disable=True)
    if slicing:
        pipe.enable_attention_slicing()
    return pipe.to(device)


def main() -> None:
    """Generate the missing anchor images for one model, rewriting meta.json after each image."""
    cfg = load_config()
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=list(MODELS), required=True)
    ap.add_argument("--n-prompts", type=int, default=50)
    ap.add_argument("--per-prompt", type=int, default=4)
    ap.add_argument("--pairs", default=str(REPO_ROOT / "data/pickapic/pairs.parquet"))
    ap.add_argument("--out", default=str(REPO_ROOT / "data/anchors"))
    ap.add_argument("--slicing", action="store_true", help="attention slicing (less memory, slower)")
    ap.add_argument("--steps", type=int, default=None)
    ap.add_argument("--size", type=int, default=None)
    ap.add_argument("--limit-images", type=int, default=None, help="stop after this many new images (timing test)")
    args = ap.parse_args()
    spec = MODELS[args.model]
    out = Path(args.out) / args.model
    out.mkdir(parents=True, exist_ok=True)
    prompts = pick_prompts(Path(args.pairs), args.n_prompts, cfg["seed"])
    prompts.to_parquet(Path(args.out) / "prompts.parquet")

    device = get_device()
    t0 = time.time()
    spec = dict(spec, steps=args.steps or spec["steps"], size=args.size or spec["size"])
    pipe = load_pipe(args.model, cfg["models"][spec["cfg_key"]], device, args.slicing)
    print(f"loaded {args.model} on {device} in {time.time() - t0:.0f}s", flush=True)
    meta_path = out / "meta.json"
    meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
    made, times = 0, []
    for i, row in prompts.iterrows():
        for j in range(args.per_prompt):
            name = f"p{i:03d}_{j}.jpg"
            if (out / name).exists():
                continue
            t = time.time()
            g = torch.Generator("cpu").manual_seed(1000 * i + j)
            img = pipe(row["prompt"], num_inference_steps=spec["steps"], guidance_scale=spec["guidance"],
                       height=spec["size"], width=spec["size"], generator=g).images[0]
            arr = np.asarray(img)
            img.save(out / name, quality=92)
            meta[name] = {"steps": spec["steps"], "size": spec["size"], "prompt_idx": int(i), "prompt_key": row["prompt_key"], "j": j, "seed": 1000 * i + j,
                          "black": bool(arr.max() < 5)}  # flags near-all-black (failed) generations
            meta_path.write_text(json.dumps(meta, indent=0))
            times.append(time.time() - t)
            made += 1
            print(f"  {name}  {times[-1]:.1f}s  (mean {np.mean(times):.1f}s)", flush=True)
            if args.limit_images and made >= args.limit_images:
                print(f"timing: {np.mean(times):.1f}s/image (first image includes warm-up)")
                return
    n_black = sum(m["black"] for m in meta.values())
    print(f"done {args.model}: {len(meta)} images, {n_black} black, {time.time() - t0:.0f}s total")


if __name__ == "__main__":
    main()
