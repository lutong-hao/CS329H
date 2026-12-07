"""Final judge experiment for the report: how far do frozen-CLIP-L judges get as data and head size grow?

    uv run python scripts/judge_scaling.py
    uv run python scripts/judge_scaling.py --sizes 3000 --seeds 0 --out outputs/judge_scaling_quick   # ~5 min check

Uses all 100k cached Pick-a-Pic v2 pairs (80k train / 10k val / 10k test, split by prompt).
For each train size n in {3k, 6k, 12k, 24k, 48k, all} and head in {linear, mlp_medium, bilinear_r64},
trains with 3 seeds (early-stopped on val log loss) and reports:
  test_acc       accuracy on the 10,006 held-out test pairs (ties dropped)
  val_unique_acc accuracy on the 318 official validation_unique non-tie pairs, the same pairs
                 PickScore scores 73.6% on (outputs/pickscore/results.json)
  top1_share     share of H = E[g gᵀ] on its top eigenvector (seed 0 only, 20k train images)
Writes outputs/judge_scaling/results.json and results.md.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from spot.features.clip import ClipEncoder  # noqa: E402
from spot.geometry.subspace import eig_desc, preference_matrix, reward_gradients  # noqa: E402
from spot.reward.model import build_head  # noqa: E402
from spot.reward.train import evaluate, load_split_tensors, train_head  # noqa: E402
from spot.utils import get_device, load_config, set_seed  # noqa: E402
from spot.utils.config import require, resolve  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pickscore_geometry import load_val_pairs  # noqa: E402

SEEDS = (0, 1, 2)
SIZES = (3000, 6000, 12000, 24000, 48000, None)  # None = all training pairs
HEADS = [
    ("linear", dict(kind="linear")),
    ("mlp_medium", dict(kind="mlp", hidden=[512, 256])),
    ("bilinear_r64", dict(kind="bilinear", rank=64)),
]


def subset(split, n, seed):
    """Random ``n`` pairs of a split tuple (f_a, f_b, f_text, y), seeded."""
    idx = torch.randperm(len(split[3]), generator=torch.Generator().manual_seed(seed))[:n]
    return tuple(t[idx] for t in split)


def top1_share(head, imgs, txts, n=20000) -> float:
    """Share of H's trace on its top eigenvector, using ``n`` random anchor images."""
    idx = torch.randperm(len(imgs), generator=torch.Generator().manual_seed(0))[:n]
    evals, _ = eig_desc(preference_matrix(reward_gradients(head, imgs[idx], txts[idx])))
    return float(evals[0] / evals.sum())


@torch.no_grad()
def acc(head, fa, fb, ft, y) -> float:
    """Fraction of pairs where the head scores the labeled winner higher (y = 1 means A won)."""
    head.eval()
    return float((((head(fa, ft) - head(fb, ft)) > 0).float() == y).float().mean())


def main() -> None:
    """Train every (train size, head, seed) cell, evaluate on test and validation_unique, and write results."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--features", default="data/features/pickapic", help="full (100k-pair) CLIP-L features")
    ap.add_argument("--out", default="outputs/judge_scaling")
    ap.add_argument("--sizes", type=int, nargs="+", default=None,
                    help="training-set sizes to run; 0 = all pairs (default: 3k 6k 12k 24k 48k and all)")
    ap.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS))
    args = ap.parse_args()
    sizes = tuple(n or None for n in args.sizes) if args.sizes else SIZES
    seeds = tuple(args.seeds)
    require(resolve(args.features) / "image_features.npz", hint="run scripts/extract_clip_features.py first")

    cfg = load_config()
    rc = dict(cfg["reward"])
    out = resolve(args.out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    splits, dim, _ = load_split_tensors(resolve(args.features))
    n_train = len(splits["train"][3])
    print("pairs per split:", {s: len(v[3]) for s, v in splits.items()}, flush=True)
    fa, fb, ft, _ = splits["train"]
    imgs, txts = torch.cat([fa, fb]), torch.cat([ft, ft])

    # the 318 official validation_unique pairs, encoded with our frozen CLIP-L
    val = load_val_pairs()
    enc = ClipEncoder.from_config(cfg, get_device(), batch_size=32)
    vu = (torch.from_numpy(enc.encode_jpegs(list(val["jpg_0"])).astype(np.float32)),
          torch.from_numpy(enc.encode_jpegs(list(val["jpg_1"])).astype(np.float32)),
          torch.from_numpy(enc.encode_texts(list(val["caption"])).astype(np.float32)),
          torch.from_numpy((val["label_0"] == 1.0).to_numpy(np.float32)))  # y = 1: jpg_0 preferred
    del enc
    print(f"validation_unique: {len(val)} pairs encoded ({time.time() - t0:.0f}s)", flush=True)

    clip = build_head("clip_score", dim)
    res: dict = {"n_train_total": n_train, "n_test": len(splits["test"][3]), "n_val_unique": len(val),
                 "clip_score": {"test_acc": evaluate(clip, splits["test"], n_boot=0)["accuracy"],
                                "val_unique_acc": acc(clip, *vu)},
                 "runs": {}}
    for n in sizes:
        n_eff = n or n_train
        for name, spec in HEADS:
            rows = []
            for s in seeds:
                sp = dict(splits, train=subset(splits["train"], n_eff, s)) if n else splits
                set_seed(s)
                m, info = train_head(build_head(dim=dim, **spec), sp, rc, s, log=lambda _: None)
                row = {"seed": s, "test_acc": evaluate(m, splits["test"], n_boot=0)["accuracy"],
                       "val_unique_acc": acc(m, *vu), "epochs": info["epochs"]}
                if s == seeds[0]:
                    row["top1_share"] = top1_share(m, imgs, txts)
                    if n is None:
                        torch.save({"state_dict": m.state_dict(), "spec": spec, "dim": dim, "clip": cfg["clip"],
                                    "n_train": n_eff}, out / f"{name}_all.pt")
                rows.append(row)
            res["runs"][f"{name}@{n_eff}"] = {"head": name, "n_train": n_eff,
                                              "params": sum(p.numel() for p in m.parameters()), "seeds": rows}
            ta = [r["test_acc"] for r in rows]
            print(f"n={n_eff:6d} {name:13s} test {np.mean(ta):.4f} ± {np.std(ta):.4f}  "
                  f"val_unique {np.mean([r['val_unique_acc'] for r in rows]):.3f}  "
                  f"top1 {rows[0]['top1_share']:.3f}  ({time.time() - t0:.0f}s)", flush=True)
        (out / "results.json").write_text(json.dumps(res, indent=2))  # save after every size

    def ms(x):
        return f"{100 * np.mean(x):.1f} ± {100 * np.std(x):.1f}"

    L = [f"Frozen CLIP-L judges on Pick-a-Pic v2. Test = {res['n_test']:,} held-out pairs (split by prompt, ties dropped); "
         f"val_unique = the {len(val)} official validation_unique pairs (PickScore: 73.6%). "
         f"{len(seeds)} seed(s); mean ± sd.", "",
         f"CLIP score (no training): test {100 * res['clip_score']['test_acc']:.1f}, "
         f"val_unique {100 * res['clip_score']['val_unique_acc']:.1f}.", "",
         "| train pairs | head | params | test acc (%) | val_unique acc (%) | top-1 share of H |",
         "|---:|---|---:|---:|---:|---:|"]
    for r in res["runs"].values():
        L.append(f"| {r['n_train']:,} | {r['head']} | {r['params']:,} | {ms([x['test_acc'] for x in r['seeds']])} | "
                 f"{ms([x['val_unique_acc'] for x in r['seeds']])} | {r['seeds'][0]['top1_share']:.3f} |")
    L.append(f"\nTotal time {time.time() - t0:.0f}s.")
    (out / "results.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
