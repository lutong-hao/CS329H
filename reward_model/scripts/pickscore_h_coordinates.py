"""Why does PickScore's H look more spread out in the distillation pipeline than in our analysis?

    uv run python scripts/pickscore_h_coordinates.py --images <storage_root>/data/images/pickapic

Same judge (PickScore_v1, revision a4e4367 as pinned by distillation/models.py), same images,
two coordinate systems for the image-side gradient g of the scalar score:

  ours      1024-d unit embedding e = Wf/|Wf|:       g = T (t - <t,e> e)
  pipeline  1280-d post-layernorm CLS f (before W):  g = Wᵀ T (t - <t,e> e) / |Wf|   (exact chain rule)
  (and pipeline without the per-image 1/|Wf| factor, to separate the two effects)

H = E[g gᵀ] (uncentered), as in both codebases. Image populations:
  sdxl_pickapic  one SDXL-family Pick-a-Pic train image per prompt (like the pipeline's teacher set)
  val_unique     both images of the 318 official validation_unique pairs (our earlier analysis)

Writes outputs/pickscore_coords/results.{json,md}.
"""
from __future__ import annotations

import argparse
import glob
import io
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch
import torch.nn.functional as F
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import spot  # noqa: E402,F401  (points the HF cache at the storage drive)
from spot.utils import get_device  # noqa: E402
from spot.utils.config import REPO_ROOT  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pickscore_geometry import load_val_pairs  # noqa: E402

REPO, REV = "yuvalkirstain/PickScore_v1", "a4e4367c6dfa7288a00c550414478f865b875800"
PROC = "laion/CLIP-ViT-H-14-laion2B-s32B-b79K"
OUT = REPO_ROOT / "outputs/pickscore_coords"
N_SDXL = 1000


def sdxl_population(images_dir: Path) -> tuple[list[bytes], list[str]]:
    """One SDXL-family image per distinct TRAIN prompt (up to N_SDXL) from the cached image parquets; returns (jpegs, prompts)."""
    pairs = pd.read_parquet(REPO_ROOT / "data/pickapic/pairs.parquet",
                            columns=["pair_id", "split", "prompt", "prompt_key", "model_a", "model_b"])
    have = {}
    for f in sorted(glob.glob(str(images_dir / "*.parquet"))):
        for pid in pq.read_table(f, columns=["pair_id"])["pair_id"].to_pylist():
            have[pid] = f
    p = pairs[(pairs.split == "train") & pairs.pair_id.isin(have)].copy()
    # which side of the pair holds the SDXL image ("" = neither)
    p["side"] = np.where(p.model_a.str.startswith("stable-diffusion-xl"), "a",
                         np.where(p.model_b.str.startswith("stable-diffusion-xl"), "b", ""))
    p = p[p.side != ""].drop_duplicates("prompt_key")
    p = p.sample(frac=1.0, random_state=329).head(N_SDXL)
    jpgs, prompts = [], []
    for f, grp in p.assign(file=p.pair_id.map(have)).groupby("file"):
        t = pq.read_table(f).to_pandas().set_index("pair_id")
        for _, r in grp.iterrows():
            jpgs.append(t.at[r.pair_id, f"jpg_{r.side}"])
            prompts.append(r.prompt)
    return jpgs, prompts


@torch.no_grad()
def encode(model, proc, jpgs, prompts, device, bs=16):
    """Returns (1280-d post-layernorm CLS features f, unit text embeddings t), both float64."""
    f_out, t_out = [], []
    for i in range(0, len(prompts), 64):
        tok = proc(text=prompts[i:i + 64], padding=True, truncation=True, max_length=77, return_tensors="pt").to(device)
        tf = model.get_text_features(**tok)
        tf = tf if torch.is_tensor(tf) else tf.pooler_output
        t_out.append(F.normalize(tf.float(), dim=-1).cpu())
    for i in range(0, len(jpgs), bs):
        ims = [Image.open(io.BytesIO(b)).convert("RGB") for b in jpgs[i:i + bs]]
        px = proc(images=ims, return_tensors="pt")["pixel_values"].to(device, next(model.parameters()).dtype)
        f_out.append(model.vision_model(pixel_values=px).pooler_output.float().cpu())  # post-layernorm CLS, 1280-d
        if i % 320 == 0:
            print(f"    {i}/{len(jpgs)} images", flush=True)
    return torch.cat(f_out).double(), torch.cat(t_out).double()


def spectrum(g: torch.Tensor) -> dict:
    """Spectrum summary of the uncentered H = E[g gᵀ]: top-1 and mean-gradient shares, k for 50/80/90%, top-64/128 shares."""
    H = g.T @ g / len(g)
    ev, U = torch.linalg.eigh(H)
    ev, U = ev.flip(0).clamp_min(0), U.flip(1)
    cum = torch.cumsum(ev, 0) / ev.sum()
    m = g.mean(0)
    k = lambda x: int((cum < x).sum()) + 1  # noqa: E731
    return {"top1_share": float(ev[0] / ev.sum()), "mean_grad_share": float(m @ m / H.trace()),
            "cos_u1_mean": float(abs(F.cosine_similarity(U[:, 0], m, dim=0))),
            "k50": k(.5), "k80": k(.8), "k90": k(.9),
            "top64_share": float(cum[63]), "top128_share": float(cum[127])}


def main() -> None:
    """Compute H's spectrum in both coordinate systems for each image population; write json/md."""
    from transformers import CLIPModel, CLIPProcessor
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", required=True, help="folder of Pick-a-Pic image parquets (extract_clip_features --save-images)")
    images_dir = Path(ap.parse_args().images)
    device = get_device()
    OUT.mkdir(parents=True, exist_ok=True)
    proc = CLIPProcessor.from_pretrained(PROC)
    model = CLIPModel.from_pretrained(REPO, revision=REV, torch_dtype=torch.float16,
                                      use_safetensors=True).to(device).eval()
    T = float(model.logit_scale.exp())
    W = model.visual_projection.weight.detach().cpu().double()  # (1024, 1280): e = normalize(W f)
    sv = torch.linalg.svdvals(W)

    val = load_val_pairs()
    pops = {"sdxl_pickapic": sdxl_population(images_dir),
            "val_unique": (list(val.jpg_0) + list(val.jpg_1), list(val.caption) * 2)}
    res = {"model": REPO, "revision": REV, "logit_scale": T,
           "W_singular_values": {"max": float(sv.max()), "min": float(sv.min()), "cond": float(sv.max() / sv.min())},
           "populations": {}}
    for name, (jpgs, prompts) in pops.items():
        print(f"{name}: {len(jpgs)} images", flush=True)
        f, t = encode(model, proc, jpgs, prompts, device)
        z = f @ W.T
        nz = z.norm(dim=-1, keepdim=True)
        e = z / nz
        g_ours = T * (t - (t * e).sum(-1, keepdim=True) * e)
        g_pipe = (g_ours / nz) @ W  # chain rule back through z = W f (row vectors: g @ W = Wᵀ g)
        g_pipe_noscale = g_ours @ W
        res["populations"][name] = {
            "n_images": len(jpgs),
            "norm_Wf_cv": float(nz.std() / nz.mean()),
            "ours_1024_unit": spectrum(g_ours),
            "pipeline_1280_preproj": spectrum(g_pipe),
            "pipeline_1280_without_1/|Wf|": spectrum(g_pipe_noscale),
        }
        print(json.dumps(res["populations"][name], indent=1), flush=True)

    (OUT / "results.json").write_text(json.dumps(res, indent=2))
    lines = [f"PickScore_v1 @ {REV[:7]}; H = E[g gᵀ] uncentered. W singular values {sv.min():.3g}–{sv.max():.3g} "
             f"(condition {res['W_singular_values']['cond']:.1f}).", "",
             "| images | coordinates | top-1 share | mean-gradient share | k for 50/80/90% | top-64 share |",
             "|---|---|---:|---:|---:|---:|"]
    for name, p in res["populations"].items():
        for c in ("ours_1024_unit", "pipeline_1280_preproj", "pipeline_1280_without_1/|Wf|"):
            s = p[c]
            lines.append(f"| {name} ({p['n_images']}) | {c} | {s['top1_share']:.3f} | {s['mean_grad_share']:.3f} | "
                         f"{s['k50']}/{s['k80']}/{s['k90']} | {s['top64_share']:.3f} |")
    lines += ["", "Pipeline's own reports (distillation runs, 1280-d): top-1 0.54 (k90 111, SDXL-only teacher, 550 prompts); "
              "0.57 (k90 134, balanced SDXL + SD1.5, 1,000 prompts)."]
    (OUT / "results.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
