"""Where does the single dominant axis in our judges' H come from? (CPU/MPS, ~2 min)

    uv run python scripts/judge_h_controls.py

For each head: split H = E[g g^T] into the mean gradient (m m^T) and the rest, and split
the rest into prompt-driven vs. image-driven parts (two images share each prompt).
Controls: the same heads untrained (random init), to see what spread a head shows with no
preference learning at all. Uses the 80k-pair seed-0 heads (committed in checkpoints/heads_80k;
scripts/judge_scaling.py rewrites them as outputs/judge_scaling/*_all.pt) and 5,000 test pairs. Writes outputs/judge_h_controls/results.{json,md}.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from spot.geometry.subspace import reward_gradients  # noqa: E402
from spot.reward.model import build_head  # noqa: E402
from spot.reward.train import load_split_tensors  # noqa: E402
from spot.utils import require, resolve  # noqa: E402

HEADS = ("linear", "mlp_medium", "bilinear_r64")
N_PAIRS = 5000


def stats(head, fa, fb, ft) -> dict:
    """Spectrum summary of H for one head on the given test pairs: top-1 / mean-gradient shares, k90, image share."""
    ga = reward_gradients(head, fa, ft).double()
    gb = reward_gradients(head, fb, ft).double()
    g = torch.cat([ga, gb])
    H = g.T @ g / len(g)
    ev = torch.linalg.eigvalsh(H).flip(0).clamp_min(0)
    m = g.mean(0)
    C = H - torch.outer(m, m)  # centered H: mean gradient removed
    evc = torch.linalg.eigvalsh(C).flip(0).clamp_min(0)
    # number of eigenvalues needed to reach fraction x of the total
    k = lambda e, x: int((torch.cumsum(e, 0) / e.sum() < x).sum()) + 1  # noqa: E731
    tr = float(H.trace())
    # within-pair (same prompt, different image) variance = image-driven part
    # half the squared pair difference = variance around the pair mean
    img_var = float(((ga - gb) ** 2).sum(1).mean() / 2)
    tot_var = float(C.trace())
    return dict(top1=float(ev[0] / ev.sum()), mean_share=float(m @ m) / tr,
                k90=k(ev, .9), centered_top1=float(evc[0] / evc.sum()), centered_k90=k(evc, .9),
                image_part_of_rest=img_var / tot_var)


def main() -> None:
    """Compare H of the trained 80k-pair heads with the same heads at random init, and write the tables."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--features", default="data/features/pickapic", help="full (100k-pair) CLIP-L features")
    ap.add_argument("--heads-dir", default="checkpoints/heads_80k",
                    help="folder with <head>.pt or <head>_all.pt (e.g. outputs/judge_scaling after a rerun)")
    ap.add_argument("--out", default="outputs/judge_h_controls")
    args = ap.parse_args()
    heads_dir = resolve(args.heads_dir)
    require(resolve(args.features) / "image_features.npz", hint="run scripts/extract_clip_features.py first")
    paths = {h: next((p for p in (heads_dir / f"{h}.pt", heads_dir / f"{h}_all.pt") if p.exists()),
                     heads_dir / f"{h}.pt") for h in HEADS}
    require(*paths.values(), hint="use checkpoints/heads_80k or run scripts/judge_scaling.py first")

    torch.manual_seed(0)
    splits, _, _ = load_split_tensors(resolve(args.features))
    fa, fb, ft, _ = splits["test"]
    idx = torch.randperm(len(ft), generator=torch.Generator().manual_seed(0))[:N_PAIRS]
    fa, fb, ft = fa[idx], fb[idx], ft[idx]

    rows = []
    for name in HEADS:
        ck = torch.load(paths[name], map_location="cpu", weights_only=False)
        head = build_head(dim=ck["dim"], **ck["spec"])
        head.load_state_dict(ck["state_dict"])
        rows.append((f"{name} trained (80k)", stats(head, fa, fb, ft)))
        torch.manual_seed(1)
        fresh = build_head(dim=ck["dim"], **ck["spec"])
        if hasattr(fresh, "B"):  # bilinear starts with B = 0 (= linear); give it a random B too
            with torch.no_grad():
                fresh.B.normal_(0, fresh.A.std().item())
        rows.append((f"{name} untrained", stats(fresh, fa, fb, ft)))

    out = resolve(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "results.json").write_text(json.dumps(dict(rows), indent=2))
    lines = ["H = E[g gᵀ] of frozen-CLIP-L judges on 10,000 test images (5,000 pairs). mean = share of tr H in the "
             "mean gradient; c. = centered H (mean removed); img%rest = share of the centered part that varies between "
             "the two images of a pair (same prompt).", "",
             "| head | top-1 share | mean-gradient share | k for 90% | centered top-1 | centered k for 90% | img%rest |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    for name, s_ in rows:
        lines.append(f"| {name} | {s_['top1']:.3f} | {s_['mean_share']:.3f} | {s_['k90']} | "
                     f"{s_['centered_top1']:.3f} | {s_['centered_k90']} | {s_['image_part_of_rest']:.3f} |")
    (out / "results.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
