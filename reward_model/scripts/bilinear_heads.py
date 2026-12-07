"""Does a full low-rank prompt-image interaction help the judge? (follow-up to the structure tests)

    uv run python scripts/bilinear_heads.py

The existing heads only see the prompt through v ⊙ c and cos(v, c) (a diagonal
interaction) or an MLP on [v, c, v ⊙ c]. Here we add r += (Aᵀc)·(Bᵀv) at rank R,
which lets the preference direction move with the prompt: w(c) = w + B Aᵀ c + ...

For each head (3 seeds), on the 3,076-pair test set:
  test accuracy, test accuracy with shuffled prompts (how much the judge relies on the prompt),
  and geometry of H = E[g gᵀ] on train images: top-1 share, mean-gradient share,
  cos(grad, grad with shuffled prompt).
Then, for the best bilinear head, accuracy of a head retrained inside the top-k
directions of its own H (same protocol as structure_tests.py part C).
Writes outputs/bilinear/results.json and results.md.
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

from spot.geometry.subspace import ProjectedReward, eig_desc, preference_matrix, reward_gradients  # noqa: E402
from spot.reward.model import build_head  # noqa: E402
from spot.reward.train import evaluate, load_split_tensors, train_head  # noqa: E402
from spot.utils import load_config, set_seed  # noqa: E402
from spot.utils.config import PILOT_FEATURES, require, resolve  # noqa: E402

SEEDS = (0, 1, 2)
HEADS = [
    ("linear", dict(kind="linear")),
    ("mlp_medium", dict(kind="mlp", hidden=[512, 256])),
    ("bilinear_r16", dict(kind="bilinear", rank=16)),
    ("bilinear_r64", dict(kind="bilinear", rank=64)),
    ("bilinear_r256", dict(kind="bilinear", rank=256)),
    ("mlp_bilinear_r64", dict(kind="bilinear", rank=64, hidden=[512, 256])),
]
KS = (1, 4, 16, 64)


def geometry(head, imgs, txts, n=20000, seed=0) -> dict:
    """Gradient geometry of `head` at n random (image, prompt) rows.

    Returns the top-1 and mean-gradient shares of H = E[g gᵀ], mean cos(g, g with shuffled prompts),
    and the top max(KS) eigenvectors of H under "_U" as a (D, max(KS)) tensor.
    """
    idx = torch.randperm(len(imgs), generator=torch.Generator().manual_seed(seed))[:n]
    g = reward_gradients(head, imgs[idx], txts[idx]).double()
    perm = torch.randperm(len(idx), generator=torch.Generator().manual_seed(seed + 1))
    g2 = reward_gradients(head, imgs[idx], txts[idx][perm]).double()
    H = preference_matrix(g)
    evals, evecs = eig_desc(H)
    m = g.mean(0)
    return {"top1_share": float(evals[0] / evals.sum()), "mean_grad_share": float(m @ m / H.trace()),
            "cos_shuffled_prompt": float(torch.nn.functional.cosine_similarity(g, g2).mean()),
            "_U": evecs[:, :max(KS)].float()}


def main() -> None:
    """Train each head over SEEDS, measure accuracy and H geometry, run the top-k retraining, and write results."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--features", default=PILOT_FEATURES, help="CLIP-L features (default: the 30k pilot subset)")
    ap.add_argument("--out", default="outputs/bilinear")
    args = ap.parse_args()
    require(resolve(args.features) / "image_features.npz", hint="run scripts/make_feature_subset.py first")
    cfg = load_config()
    rc = dict(cfg["reward"])
    out = resolve(args.out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    splits, dim, _ = load_split_tensors(resolve(args.features))
    fa, fb, ft, _ = splits["train"]
    # both images of every train pair, each with its own prompt (prompt features duplicated to match)
    imgs, txts = torch.cat([fa, fb]), torch.cat([ft, ft])
    te_a, te_b, te_t, te_y = splits["test"]
    quiet = lambda s: None  # noqa: E731

    res: dict = {"heads": {}}
    bases: dict = {}
    for name, spec in HEADS:
        rows = []
        for s in SEEDS:
            set_seed(s)
            m = build_head(dim=dim, **spec)
            m, info = train_head(m, splits, rc, s, log=quiet)
            perm = torch.randperm(len(te_y), generator=torch.Generator().manual_seed(s))
            geo = geometry(m, imgs, txts, seed=s)
            if s == SEEDS[0]:
                bases[name] = geo["_U"]
            rows.append({"test_acc": evaluate(m, splits["test"], n_boot=0)["accuracy"],
                         "test_log_loss": evaluate(m, splits["test"], n_boot=0)["log_loss"],
                         "shuffled_prompt_acc": evaluate(m, (te_a, te_b, te_t[perm], te_y), n_boot=0)["accuracy"],
                         "epochs": info["epochs"], **{k: v for k, v in geo.items() if not k.startswith("_")}})
        res["heads"][name] = {"spec": spec, "params": sum(p.numel() for p in m.parameters()), "seeds": rows}
        a = [r["test_acc"] for r in rows]
        print(f"{name:18s} acc {np.mean(a):.3f} ± {np.std(a):.3f}  "
              f"shuffled {np.mean([r['shuffled_prompt_acc'] for r in rows]):.3f}  "
              f"top1 {np.mean([r['top1_share'] for r in rows]):.3f}  ({time.time() - t0:.0f}s)", flush=True)

    # top-k of the best bilinear judge's H, vs. the same for mlp_medium (reference)
    bil = [n for n, _ in HEADS if n.startswith(("bilinear", "mlp_bilinear"))]
    best = max(bil, key=lambda n: np.mean([r["test_acc"] for r in res["heads"][n]["seeds"]]))
    res["best_bilinear"] = best
    res["top_k"] = {}
    for name in ("mlp_medium", best):
        res["top_k"][name] = {}
        for k in KS:
            accs = []
            for s in SEEDS:
                set_seed(s)
                m, _ = train_head(ProjectedReward(bases[name][:, :k]), splits, rc, s, log=quiet)
                accs.append(evaluate(m, splits["test"], n_boot=0)["accuracy"])
            res["top_k"][name][k] = accs
            print(f"top-k  {name:18s} k={k:2d}  {np.mean(accs):.3f}  ({time.time() - t0:.0f}s)", flush=True)

    (out / "results.json").write_text(json.dumps(res, indent=2))

    def ms(x):
        return f"{np.mean(x):.3f} ± {np.std(x):.3f}"

    L = ["## Judges (test set, 3,076 pairs, 3 seeds)", "",
         "| head | params | test acc | test log loss | acc w/ shuffled prompts | top-1 share of H | "
         "mean-grad share | cos(grad, grad w/ shuffled prompt) |", "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for name, h in res["heads"].items():
        r = h["seeds"]
        g = lambda k: ms([x[k] for x in r])  # noqa: E731
        L.append(f"| {name} | {h['params']:,} | {g('test_acc')} | {g('test_log_loss')} | {g('shuffled_prompt_acc')} | "
                 f"{g('top1_share')} | {g('mean_grad_share')} | {g('cos_shuffled_prompt')} |")
    L += ["", f"## Head retrained inside the top-k directions of each judge's H (best bilinear: {best})", "",
          "| k | " + " | ".join(res["top_k"]) + " |", "|---:|" + "---:|" * len(res["top_k"])]
    for k in KS:
        L.append(f"| {k} | " + " | ".join(ms(res["top_k"][n][k]) for n in res["top_k"]) + " |")
    L.append(f"\nTotal time {time.time() - t0:.0f}s.")
    (out / "results.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
