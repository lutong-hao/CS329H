"""Does a small preference-sensitive subspace keep the judge's accuracy? (TODO 0.6)

    uv run python scripts/subspace_analysis.py --features data/features/pickapic --reward-dir outputs/reward

PROXY NOTE: the proposal builds H from an anchor bank of SDXL + SD 1.5 samples
(TODO 0.5). Until that exists, anchors are real Pick-a-Pic TRAIN images
(mostly SDXL-family). Pass a different --anchors-npz later to use the real bank.

Steps:
  1. Load the best reward head from TODO 0.4 (lowest validation log loss).
  2. g = d r / d f at anchor images; H = mean g gᵀ; eigendecompose; k90 = 90% energy.
  3. For k in sweep: retrain a head on z = Uᵀ v for U = preference / PCA / random (3 seeds),
     plus the same head on all 768 dims as the reference. Report TEST accuracy.
Outputs (--out): geometry.npz (eigenvalues, top-128 U), results.json/.md, spectrum.png, acc_vs_k.png
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from spot.geometry.subspace import (  # noqa: E402
    ProjectedReward, eig_desc, k_for_energy, pca_basis, preference_matrix, random_basis, reward_gradients)
from spot.reward.model import build_head  # noqa: E402
from spot.reward.train import evaluate, load_split_tensors, train_head  # noqa: E402
from spot.utils import load_config, set_seed  # noqa: E402
from spot.utils.config import PILOT_FEATURES, resolve  # noqa: E402

RANDOM_SEEDS = (0, 1, 2)



def main() -> None:
    """Build H from the chosen head, retrain projected heads for each k and basis type, and write results and plots."""
    cfg = load_config()
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", default=PILOT_FEATURES,
                    help="CLIP-L features (default: the 30k pilot subset the paper used)")
    ap.add_argument("--reward-dir", default="outputs/reward")
    ap.add_argument("--out", default="outputs/subspace")
    ap.add_argument("--n-anchors", type=int, default=20000)
    ap.add_argument("--anchors-npz", default=None, help="anchor bank features (scripts/anchor_analysis.py); default: Pick-a-Pic train proxy")
    ap.add_argument("--head", default=None, help="reward head for H (default: lowest val log loss)")
    args = ap.parse_args()
    set_seed(cfg["seed"])
    out = resolve(args.out)
    t0 = time.time()

    splits, dim, _ = load_split_tensors(resolve(args.features))
    out.mkdir(parents=True, exist_ok=True)
    rdir = resolve(args.reward_dir)
    res = json.loads((rdir / "results.json").read_text())
    trained = {k: v for k, v in res.items() if v["params"] > 0}  # skip clip_score (nothing trained)
    head_name = args.head or min(trained, key=lambda k: trained[k]["val"]["log_loss"])
    ckpt = torch.load(rdir / f"{head_name}.pt", weights_only=False)
    head = build_head(dim=ckpt["dim"], **ckpt["spec"])
    head.load_state_dict(ckpt["state_dict"])
    head.requires_grad_(False)
    print(f"reward head for geometry: {head_name} (val log loss {trained[head_name]['val']['log_loss']:.4f})")

    # Anchors: TRAIN-split images (both sides), with their prompts.
    f_a, f_b, f_t, _ = splits["train"]
    if args.anchors_npz:
        bank = np.load(resolve(args.anchors_npz))
        imgs = torch.from_numpy(bank["f_img"].astype(np.float32))
        txts = torch.from_numpy(bank["f_txt"].astype(np.float32))
        anchor_name = f"anchor bank {Path(args.anchors_npz).name} ({', '.join(sorted(set(bank['model'].tolist())))})"
    else:
        imgs, txts = torch.cat([f_a, f_b]), torch.cat([f_t, f_t])
        anchor_name = "pickapic_train_proxy"
    idx = torch.randperm(len(imgs), generator=torch.Generator().manual_seed(cfg["seed"]))[: args.n_anchors]
    grads = reward_gradients(head, imgs[idx], txts[idx])
    H = preference_matrix(grads)
    evals, evecs = eig_desc(H)
    energy = (torch.cumsum(evals, 0) / evals.sum()).numpy()
    k90 = k_for_energy(evals, cfg["geometry"]["energy_threshold"])
    stats = {f"energy_top{k}": float(energy[k - 1]) for k in (1, 4, 8, 16, 32, 64, 128)}
    print(f"anchors={len(idx)}  k90={k90}  " + "  ".join(f"{k}:{v:.3f}" for k, v in stats.items()))
    np.savez(out / "geometry.npz", eigenvalues=evals.numpy(), U_top128=evecs[:, :128].float().numpy(),
             k90=k90, head=head_name, anchors=anchor_name)

    # Retrain projected heads.
    ks = sorted({k for k in cfg["geometry"]["k_sweep"] + [k90] if k <= 256})
    v_train = F.normalize(torch.cat([f_a, f_b]), dim=-1)
    pca_full = pca_basis(v_train, max(ks))
    rc = dict(cfg["reward"], early_stop_patience=3)

    def run(basis: torch.Tensor, seed: int) -> dict:
        """Train a ProjectedReward on ``basis``; returns its test metrics plus epochs used."""
        set_seed(seed)
        m = ProjectedReward(basis)
        m, info = train_head(m, splits, rc, seed, log=lambda s: None)
        r = evaluate(m, splits["test"], n_boot=200)
        r["epochs"] = info["epochs"]
        return r

    results: dict = {"anchors_source": anchor_name, "head": head_name, "k90": k90, "anchors": int(len(idx)), "energy": stats, "by_k": {}}
    full = run(torch.eye(dim), cfg["seed"])
    results["full_768"] = full
    print(f"  full 768-dim reference: test acc {full['accuracy']:.3f}")
    for k in ks:
        row = {"preference": run(evecs[:, :k].float(), cfg["seed"]),
               "pca": run(pca_full[:, :k], cfg["seed"])}
        rand = [run(random_basis(dim, k, s), cfg["seed"]) for s in RANDOM_SEEDS]
        row["random_mean"] = {"accuracy": float(np.mean([r["accuracy"] for r in rand])),
                              "accuracy_std": float(np.std([r["accuracy"] for r in rand])),
                              "log_loss": float(np.mean([r["log_loss"] for r in rand]))}
        results["by_k"][k] = row
        print(f"  k={k:3d}  preference {row['preference']['accuracy']:.3f}  pca {row['pca']['accuracy']:.3f}  "
              f"random {row['random_mean']['accuracy']:.3f}±{row['random_mean']['accuracy_std']:.3f}  ({time.time() - t0:.0f}s)")
    (out / "results.json").write_text(json.dumps(results, indent=2))

    # Table: share of the full model's above-chance accuracy that each k-dim head keeps.
    def kept(acc: float) -> str:
        return f"{(acc - 0.5) / max(full['accuracy'] - 0.5, 1e-9):.0%}"

    lines = [f"Reward head used for H: `{head_name}`. Anchors: {len(idx):,} from {anchor_name}. "
             f"k for 90% of H's energy: **{k90}**.", "",
             f"Full 768-dim head: test accuracy **{full['accuracy']:.3f}** "
             f"(95% CI {full['acc_ci95'][0]:.3f}–{full['acc_ci95'][1]:.3f}).", "",
             "| k | preference (Uₖ) | PCA | random (mean ± sd, 3 seeds) | preference keeps |", "|---:|---:|---:|---:|---:|"]
    for k, row in results["by_k"].items():
        p, c, r = row["preference"], row["pca"], row["random_mean"]
        lines.append(f"| {k} | {p['accuracy']:.3f} | {c['accuracy']:.3f} | {r['accuracy']:.3f} ± {r['accuracy_std']:.3f} | {kept(p['accuracy'])} |")
    lines.append("\n\"keeps\" = (acc − 0.5) / (full acc − 0.5): the share of the full model's above-chance accuracy.")
    (out / "results.md").write_text("\n".join(lines) + "\n")
    print("\n" + "\n".join(lines))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(5, 3.5))
    ax.plot(np.arange(1, 129), energy[:128], color="#2f6fdf")
    ax.axhline(0.9, ls="--", color="gray", lw=1)
    ax.axvline(k90, ls=":", color="gray", lw=1)
    ax.set(xlabel="k (top eigen-directions of H)", ylabel="share of reward sensitivity", title="Spectrum of H", ylim=(0, 1.01))
    fig.tight_layout(); fig.savefig(out / "spectrum.png", dpi=150); plt.close(fig)

    fig, ax = plt.subplots(figsize=(5.5, 3.8))
    kk = list(results["by_k"])
    for key, label, color in [("preference", "preference Uₖ", "#2f6fdf"), ("pca", "PCA", "#e07b39"), ("random_mean", "random", "#888888")]:
        ax.plot(kk, [results["by_k"][k][key]["accuracy"] for k in kk], marker="o", label=label, color=color)
    ax.axhline(full["accuracy"], ls="--", color="black", lw=1, label="full 768-dim")
    ax.axhline(0.5, ls=":", color="gray", lw=1, label="chance")
    ax.set_xscale("log", base=2)
    ax.set(xlabel="k (dimensions kept)", ylabel="test accuracy", title="Preference accuracy vs. subspace size")
    ax.legend(fontsize=8); fig.tight_layout(); fig.savefig(out / "acc_vs_k.png", dpi=150); plt.close(fig)
    print(f"\nwrote {out} ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
