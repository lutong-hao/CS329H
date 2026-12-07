"""Does PickScore also rank images by one shared "quality" direction? (follow-up to 0.6)

    uv run python scripts/pickscore_geometry.py [--comparison path/to/comparison-standalone.html]

PickScore: s(prompt, image) = T * t(prompt) . v(image), with t and v unit CLIP-H embeddings.
For a fixed prompt its uphill direction in image-embedding space is t (projected onto the
sphere's tangent plane). So the question "is it one direction?" becomes: do all prompts'
t share a big common component m that does the ranking?

Controls: zero-shot CLIP-H (same architecture, not fine-tuned on preferences: tells us how
much shared component is just CLIP's modality gap) and our frozen-CLIP-L judge.

Eval pairs: Pick-a-Pic v2 validation_unique (500 pairs; never used to train PickScore,
which held out its val/test prompts, nor our judge). Ties dropped, like our test set.
m = mean text embedding over 5,000 of OUR train prompts (not fitted on the eval pairs).
Writes outputs/pickscore/results.json (+ cached embeddings).
"""

from __future__ import annotations

import argparse
import base64
import html
import io
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from spot.features.clip import ClipEncoder  # noqa: E402
from spot.reward.model import build_head  # noqa: E402
from spot.utils import get_device, load_config  # noqa: E402
from spot.utils.config import REPO_ROOT, require, resolve  # noqa: E402

OUT = REPO_ROOT / "outputs/pickscore"
MODELS = {"pickscore": "yuvalkirstain/PickScore_v1", "clip_h": "laion/CLIP-ViT-H-14-laion2B-s32B-b79K"}
# PickScore pinned to the revision our results (and the distillation pipeline) used
REVISIONS = {"yuvalkirstain/PickScore_v1": "a4e4367c6dfa7288a00c550414478f865b875800"}
PROC = "laion/CLIP-ViT-H-14-laion2B-s32B-b79K"


def raw(x):
    """Image cells are raw bytes or {"bytes": ...}; return the bytes."""
    return x["bytes"] if isinstance(x, dict) else x


def load_val_pairs() -> pd.DataFrame:
    """Download Pick-a-Pic v2 validation_unique; keep non-tie pairs of different images, JPEG bytes in jpg_0/jpg_1."""
    from huggingface_hub import hf_hub_download
    p = hf_hub_download("liuhuohuo2/pick-a-pic-v2", "data/validation_unique-00000-of-00001-33ead111845fc9c4.parquet",
                        repo_type="dataset")
    df = pd.read_parquet(p, columns=["caption", "jpg_0", "jpg_1", "label_0", "label_1", "are_different"])
    df = df[df["are_different"] & df["label_0"].isin([0.0, 1.0])].reset_index(drop=True)
    df["jpg_0"], df["jpg_1"] = df["jpg_0"].map(raw), df["jpg_1"].map(raw)
    return df


def comparison_images(path: Path) -> pd.DataFrame:
    """Parse a teammate's comparison HTML into rows (method, prompt, bytes), dropping black images."""
    src = path.read_text(encoding="utf-8", errors="replace")
    recs = []
    for r in re.findall(r"<tr>\s*(<td>.*?)</tr>", src, flags=re.S):
        tds = re.findall(r'<td>.*?src="data:image/\w+;base64,([^"]+)".*?alt="([^"]*)".*?<small>(.*?)</small></td>', r, flags=re.S)
        if len(tds) == 3:
            for col, (b64, alt, _caption) in zip(("sdxl", "sd15", "sft"), tds):
                recs.append(dict(method=col, prompt=html.unescape(alt), bytes=base64.b64decode(b64)))
    df = pd.DataFrame(recs)
    df["black"] = [np.asarray(Image.open(io.BytesIO(b)).convert("L").resize((64, 64))).max() < 10 for b in df["bytes"]]
    return df[~df["black"]].reset_index(drop=True)


def _feat(x):
    """transformers>=5 returns an output object whose pooler_output is the projected feature."""
    return x if torch.is_tensor(x) else x.pooler_output


@torch.no_grad()
def embed(repo: str, texts: list[str], images: list[bytes], device: str, bs: int = 16):
    """Embed texts and images with a CLIP model; returns (unit text feats, unit image feats, logit scale T)."""
    from transformers import CLIPModel, CLIPProcessor
    proc = CLIPProcessor.from_pretrained(PROC)
    model = CLIPModel.from_pretrained(repo, revision=REVISIONS.get(repo), torch_dtype=torch.float16,
                                      use_safetensors=True).to(device).eval()
    T = float(model.logit_scale.exp())
    t_out, v_out = [], []
    for i in range(0, len(texts), 64):
        tok = proc(text=texts[i:i + 64], padding=True, truncation=True, max_length=77, return_tensors="pt").to(device)
        t_out.append(F.normalize(_feat(model.get_text_features(**tok)).float(), dim=-1).cpu())
    for i in range(0, len(images), bs):
        ims = [Image.open(io.BytesIO(b)).convert("RGB") for b in images[i:i + bs]]
        px = proc(images=ims, return_tensors="pt")["pixel_values"].to(device, torch.float16)
        v_out.append(F.normalize(_feat(model.get_image_features(pixel_values=px)).float(), dim=-1).cpu())
        if i % 320 == 0:
            print(f"    {repo.split('/')[-1]}: {i}/{len(images)} images", flush=True)
    del model
    if device == "mps":
        torch.mps.empty_cache()
    return torch.cat(t_out), torch.cat(v_out), T


def spectrum(M: torch.Tensor) -> dict:
    """Share of E[x xᵀ] in the top direction, its mean-vector share, and k for 50/80/90%."""
    M = M.double()
    H = M.T @ M / len(M)
    ev = torch.linalg.eigvalsh(H).flip(0).clamp_min(0)
    cum = torch.cumsum(ev, 0) / ev.sum()
    m = M.mean(0)
    Hc = H - torch.outer(m, m)
    evc = torch.linalg.eigvalsh(Hc).flip(0).clamp_min(0)
    cumc = torch.cumsum(evc, 0) / evc.sum()
    # number of eigenvalues needed to reach cumulative share x
    k = lambda c, x: int((c < x).sum()) + 1  # noqa: E731
    return {"top1_share": float(ev[0] / ev.sum()), "mean_vector_share": float(m @ m / H.trace()),
            "k_50_80_90": [k(cum, .5), k(cum, .8), k(cum, .9)], "centered_k_50_80_90": [k(cumc, .5), k(cumc, .8), k(cumc, .9)]}


def rank_tests(t_pairs, va, vb, y, m, seed=0) -> dict:
    """Accuracy of ranking each pair with: the full prompt direction t, only the shared
    direction m, only the prompt-specific remainder t - m, a shuffled prompt, and
    the top eigendirection u1 of the image-side H."""
    d = va - vb
    perm = torch.randperm(len(y), generator=torch.Generator().manual_seed(seed))
    acc = lambda s: float(((s > 0).float() == y).float().mean())  # noqa: E731
    full, mean_only, resid = (t_pairs * d).sum(-1), d @ m, ((t_pairs - m) * d).sum(-1)
    # image-side gradients: tangent part of t at each image (both sides of each pair)
    V, Tt = torch.cat([va, vb]), torch.cat([t_pairs, t_pairs])
    g = Tt - (Tt * V).sum(-1, keepdim=True) * V
    gs = torch.cat([t_pairs[perm], t_pairs[perm]])
    gs = gs - (gs * V).sum(-1, keepdim=True) * V
    G = g.double()
    H = G.T @ G / len(G)
    ev, U = torch.linalg.eigh(H)
    u1 = U[:, -1].float()
    u1 = u1 * torch.sign(g.mean(0) @ u1)  # eigh sign is arbitrary; point u1 uphill
    return {"acc_full": acc(full), "acc_shared_direction_only": acc(mean_only), "acc_prompt_specific_only": acc(resid),
            "acc_shuffled_prompt": acc((t_pairs[perm] * d).sum(-1)), "acc_image_H_u1_ruler": acc(d @ u1),
            "corr_full_vs_shared_gap": float(np.corrcoef(full.numpy(), mean_only.numpy())[0, 1]),
            "image_H": {"top1_share": float(ev[-1] / ev.sum()), "mean_grad_share": float(g.mean(0).double() @ g.mean(0).double() / H.trace()),
                        "cos_grad_vs_shuffled_prompt": float(F.cosine_similarity(g, gs).mean())}}


def main() -> None:
    """Run the spectrum and ranking tests for PickScore, zero-shot CLIP-H and our CLIP-L judges; write results.json."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n-train-prompts", type=int, default=5000)
    ap.add_argument("--comparison", default=None, help="teammate's comparison-standalone.html (optional)")
    ap.add_argument("--pairs", default="data/pickapic/pairs.parquet", help="from prepare_pickapic.py")
    ap.add_argument("--reward-dir", default="outputs/reward", help="heads from train_reward.py")
    ap.add_argument("--geometry", default="outputs/subspace_mlp/geometry.npz", help="from subspace_analysis.py")
    ap.add_argument("--out", default="outputs/pickscore")
    args = ap.parse_args()
    require(args.pairs, hint="run scripts/prepare_pickapic.py first")
    require(*(resolve(args.reward_dir) / f"{j}.pt" for j in ("clip_score", "linear", "mlp_medium")),
            hint="run scripts/train_reward.py first")
    require(args.geometry, hint="run scripts/subspace_analysis.py --head mlp_medium --out outputs/subspace_mlp first")
    if args.comparison:
        require(args.comparison, hint="pass the path of the teammate comparison file, or drop --comparison")
    global OUT
    OUT = resolve(args.out)
    OUT.mkdir(parents=True, exist_ok=True)
    cfg, device = load_config(), get_device()
    pairs = pd.read_parquet(resolve(args.pairs), columns=["split", "prompt", "prompt_key"])
    train_prompts = (pairs[pairs["split"] == "train"].drop_duplicates("prompt_key")
                     .sample(n=args.n_train_prompts, random_state=0)["prompt"].tolist())
    val = load_val_pairs()
    y = torch.from_numpy((val["label_0"] == 1.0).to_numpy(np.float32))
    print(f"validation_unique: {len(val)} non-tie pairs, {val['caption'].nunique()} prompts", flush=True)
    comp = comparison_images(Path(args.comparison)) if args.comparison else None
    imgs = list(val["jpg_0"]) + list(val["jpg_1"]) + (list(comp["bytes"]) if comp is not None else [])
    texts = train_prompts + list(val["caption"]) + (list(comp["prompt"]) if comp is not None else [])
    n_tr, n_val = len(train_prompts), len(val)
    res: dict = {"n_val_pairs": n_val, "n_train_prompts_for_m": n_tr}

    for name, repo in MODELS.items():
        cache = OUT / f"emb_{name}.npz"
        if cache.exists():
            z = np.load(cache)
            t, v, T = torch.from_numpy(z["t"]), torch.from_numpy(z["v"]), float(z["T"])
        else:
            print(f"embedding with {name} ...", flush=True)
            t, v, T = embed(repo, texts, imgs, device)
            np.savez(cache, t=t.numpy(), v=v.numpy(), T=T)
        # texts = [train prompts | val captions | comparison]; images = [jpg_0 | jpg_1 | comparison]
        t_tr, t_val = t[:n_tr], t[n_tr:n_tr + n_val]
        va, vb = v[:n_val], v[n_val:2 * n_val]
        m = t_tr.mean(0)
        r = {"logit_scale": T, "text_side": spectrum(t_tr), **rank_tests(t_val, va, vb, y, m)}
        if comp is not None:
            t_c, v_c = t[n_tr + n_val:], v[2 * n_val:]
            full, shared = (t_c * v_c).sum(-1).numpy(), (v_c @ m).numpy()
            meth, pr = comp["method"].to_numpy(), comp["prompt"].to_numpy()
            def win(s, a, b):  # all-pairs win rate per prompt, averaged  # noqa: E306
                w = [float((s[(pr == p) & (meth == a)][:, None] > s[(pr == p) & (meth == b)][None, :]).mean())
                     for p in np.unique(pr) if ((pr == p) & (meth == a)).any() and ((pr == p) & (meth == b)).any()]
                return float(np.mean(w))
            r["teacher_check"] = {k: {"sdxl>sd15": win(s, "sdxl", "sd15"), "sft>sd15": win(s, "sft", "sd15"), "sdxl>sft": win(s, "sdxl", "sft")}
                                  for k, s in (("full", full), ("shared_direction_only", shared))}
        res[name] = r
        print(name, json.dumps(r, indent=1), flush=True)

    # our frozen CLIP-L judge on the same pairs
    enc = ClipEncoder.from_config(cfg, device, batch_size=32)
    fa = torch.from_numpy(enc.encode_jpegs(list(val["jpg_0"])).astype(np.float32))
    fb = torch.from_numpy(enc.encode_jpegs(list(val["jpg_1"])).astype(np.float32))
    ft = torch.from_numpy(enc.encode_texts(list(val["caption"])).astype(np.float32))
    ours = {}
    for name in ("clip_score", "linear", "mlp_medium"):
        ck = torch.load(resolve(args.reward_dir) / f"{name}.pt", weights_only=False)
        h = build_head(dim=ck["dim"], **ck["spec"]); h.load_state_dict(ck["state_dict"]); h.eval()
        with torch.no_grad():
            ours[name] = float((((h(fa, ft) - h(fb, ft)) > 0).float() == y).float().mean())
    U = torch.from_numpy(np.load(resolve(args.geometry))["U_top128"][:, 0]).float()
    d = F.normalize(fa, dim=-1) - F.normalize(fb, dim=-1)
    with torch.no_grad():  # orient +u1 = higher judge score (uses scores, not the labels)
        sc = h(fa, ft).numpy()
    U = U * float(np.sign(np.corrcoef((F.normalize(fa, dim=-1) @ U).numpy(), sc)[0, 1]))
    ours["u1_ruler"] = float((((d @ U) > 0).float() == y).float().mean())
    res["ours_clip_l"] = ours
    print("ours", ours)
    (OUT / "results.json").write_text(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
