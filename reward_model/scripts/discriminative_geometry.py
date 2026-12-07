"""Which image directions actually carry the judge's ranking? (follow-up to pickscore_geometry)

    uv run python scripts/discriminative_geometry.py

H = E[g gᵀ] ranks directions by how big the gradients are, not by whether images differ
along them. The score gap of a pair is Δ = gᵀd (d = v_a - v_b), so a direction matters
only if both g and d have energy on it. We compare four label-free k-dim bases, each
fitted on one set of pairs and tested on held-out pairs:

  H     top eigenvectors of E[g gᵀ]                       (what we used so far)
  PCA   top eigenvectors of Σ = E[d dᵀ]                   (how images differ)
  VW    Σ^½ w for top eigenvectors w of Σ^½ H Σ^½         (variance-weighted H)
  GAP   top eigenvectors of E[Δ · sym(g dᵀ)]              (directions whose gap tracks Δ)

For each basis B (orthonormal) and k we keep only the part of each pair inside span(B):
  prompt-aware  Δ_B = gᵀ P d      (the judge's own prompt gradient; what SPOT keeps if it
                                   matches pairs inside the subspace)
  prompt-free   Δ_B = ḡᵀ P d      (one shared ruler ḡ = mean gradient, no prompt)
and report agreement with human labels and with the full judge's winner.

PickScore: cached CLIP-H embeddings (outputs/pickscore/emb_pickscore.npz). Fit on the
teammate's unlabeled within-prompt pairs + half the 318 validation_unique pairs, test on the
other half (5 random 2-fold splits). Our MLP judge: fit on 20k train pairs, test on the full
test split. Writes outputs/discriminative/results.json.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from spot.geometry.subspace import reward_gradients  # noqa: E402
from spot.reward.model import build_head  # noqa: E402
from spot.reward.train import load_split_tensors  # noqa: E402
from spot.utils.config import PILOT_FEATURES, REPO_ROOT, require, resolve  # noqa: E402

OUT = REPO_ROOT / "outputs/discriminative"
KS = [1, 2, 4, 8, 16, 32, 64, 128]
N_TR_PROMPTS, N_VAL = 5000, 318


def tangent(t, v):
    """Project rows of t onto the tangent plane of the unit sphere at v (rows of v unit-norm).

    For a score s = t·v on unit-norm v this is the sphere gradient of s; returns (N, D).
    """
    return t - (t * v).sum(-1, keepdim=True) * v


def eig_top(M, k):
    """Top-k eigenvectors of symmetric M, sorted by eigenvalue (largest first), as a (D, k) float tensor."""
    ev, U = torch.linalg.eigh(M.double())
    return U[:, ev.argsort(descending=True)[:k]].float()


def sqrtm_psd(S, shrink=1e-3):
    """Symmetric square root of a PSD matrix, in float64.

    Negative eigenvalues are clipped to 0 and a small ridge (shrink × mean eigenvalue) is added first.
    """
    ev, U = torch.linalg.eigh(S.double())
    ev = ev.clamp_min(0) + shrink * ev.clamp_min(0).mean()
    return (U * ev.sqrt()) @ U.T


def fit_bases(g_img, d, g_pair, kmax):
    """g_img: gradients at images (for H); d, g_pair: pair differences and mean pair gradients."""
    kmax = min(kmax, len(d) - 1)
    H = g_img.double().T @ g_img.double() / len(g_img)
    D = torch.cat([d, -d]).double()  # d's sign is arbitrary
    S = D.T @ D / len(D)
    R = sqrtm_psd(S)
    W = eig_top(R @ H @ R, kmax).double()
    vw, _ = torch.linalg.qr(R @ W)  # keep order: column i of Q spans the first i VW directions
    delta = (g_pair * d).sum(-1, keepdim=True).double()
    A = (g_pair.double() * delta).T @ d.double() / len(d)
    return {"H": eig_top(H, kmax), "PCA": eig_top(S, kmax), "VW": vw.float(), "GAP": eig_top(A + A.T, kmax)}


def evaluate(bases, d, g_pair, gbar, y, full):
    """Score held-out pairs inside span(B[:, :k]) for each basis and k in KS.

    Returns {basis: {k: metrics}} with accuracy vs. labels y and agreement with the full judge gap `full`.
    """
    out = {}
    for name, B in bases.items():
        r = {}
        for k in KS:
            if k > B.shape[1]:
                continue
            Bk = B[:, :k]
            pd_ = d @ Bk
            # with orthonormal Bk, P = Bk Bkᵀ, so (Bkᵀg)·(Bkᵀd) = gᵀ P d without forming the D×D projector
            aware = ((g_pair @ Bk) * pd_).sum(-1)
            free = pd_ @ (Bk.T @ gbar)
            r[k] = {"aware_human": float(((aware > 0).float() == y).float().mean()),
                    "aware_agree_full": float(((aware > 0) == (full > 0)).float().mean()),
                    "free_human": float(((free > 0).float() == y).float().mean())}
        out[name] = r
    return out


def average(runs):
    """Average nested {basis: {k: {metric: value}}} results over a list of runs."""
    keys = runs[0].keys()
    return {b: {k: {m: float(np.mean([r[b][k][m] for r in runs])) for m in runs[0][b][k]}
                for k in runs[0][b]} for b in keys}


def pickscore(emb_path: Path) -> dict:
    """Compare the four bases on PickScore embeddings, averaged over 5 random 2-fold splits of the validation pairs."""
    z = np.load(emb_path)
    t, v = torch.from_numpy(z["t"]).float(), torch.from_numpy(z["v"]).float()
    t_val, va, vb = t[N_TR_PROMPTS:N_TR_PROMPTS + N_VAL], v[:N_VAL], v[N_VAL:2 * N_VAL]
    # positional layout of the cache: v = [val image a | val image b | teammate images];
    # t_c / v_c hold one prompt row per teammate image
    t_c, v_c = t[N_TR_PROMPTS + N_VAL:], v[2 * N_VAL:]
    # drop safety-blacked images: they share one embedding
    near = (v_c @ v_c.T > 0.999).sum(1)
    keep = near == 1
    t_c, v_c = t_c[keep], v_c[keep]
    # unlabeled within-prompt pairs of the teammate's images
    # identical prompt embeddings -> same prompt id; pair up all i < j images of the same prompt
    _, pid = torch.unique(t_c, dim=0, return_inverse=True)
    i, j = torch.triu_indices(len(v_c), len(v_c), 1)
    same = pid[i] == pid[j]
    i, j = i[same], j[same]
    d_c = v_c[i] - v_c[j]
    # PickScore is s = t·v, so its gradient at an image is tangent(t, v); pair gradient = mean of both ends
    gp_c = (tangent(t_c[i], v_c[i]) + tangent(t_c[j], v_c[j])) / 2
    gi_c = tangent(t_c, v_c)
    # validation pairs; y=1 when image a was preferred
    import pandas as pd
    from huggingface_hub import hf_hub_download
    p = hf_hub_download("liuhuohuo2/pick-a-pic-v2", "data/validation_unique-00000-of-00001-33ead111845fc9c4.parquet",
                        repo_type="dataset")
    df = pd.read_parquet(p, columns=["label_0", "are_different"])
    df = df[df["are_different"] & df["label_0"].isin([0.0, 1.0])].reset_index(drop=True)
    y = torch.from_numpy((df["label_0"] == 1.0).to_numpy(np.float32))
    assert len(y) == N_VAL
    d_v = va - vb
    gp_v = (tangent(t_val, va) + tangent(t_val, vb)) / 2
    full = (t_val * d_v).sum(-1)
    runs = []
    for seed in range(5):
        perm = torch.randperm(N_VAL, generator=torch.Generator().manual_seed(seed))
        for fit_idx, te_idx in ((perm[:N_VAL // 2], perm[N_VAL // 2:]), (perm[N_VAL // 2:], perm[:N_VAL // 2])):
            d_fit = torch.cat([d_c, d_v[fit_idx]])
            gp_fit = torch.cat([gp_c, gp_v[fit_idx]])
            gi_fit = torch.cat([gi_c, tangent(t_val[fit_idx], va[fit_idx]), tangent(t_val[fit_idx], vb[fit_idx])])
            bases = fit_bases(gi_fit, d_fit, gp_fit, max(KS))
            runs.append(evaluate(bases, d_v[te_idx], gp_v[te_idx], gp_fit.mean(0), y[te_idx], full[te_idx]))
    return {"n_fit_pairs_teammate": int(len(d_c)), "n_test_pairs_per_fold": N_VAL // 2,
            "full_acc": float(((full > 0).float() == y).float().mean()), "by_basis": average(runs)}


def ours(features: Path, reward_dir: Path, n_fit=20000) -> dict:
    """Same comparison for our MLP judge: fit bases on n_fit train pairs, evaluate on the full test split."""
    ck = torch.load(reward_dir / "mlp_medium.pt", weights_only=False)
    judge = build_head(dim=ck["dim"], **ck["spec"])
    judge.load_state_dict(ck["state_dict"])
    judge.eval()
    splits, _, _ = load_split_tensors(features)

    def prep(split, n=None):
        """Return d = v_a - v_b, mean pair gradient, stacked image gradients (2N, D), labels, and the judge gap."""
        fa, fb, ft, y = splits[split]
        if n:
            idx = torch.randperm(len(y), generator=torch.Generator().manual_seed(0))[:n]
            fa, fb, ft, y = fa[idx], fb[idx], ft[idx], y[idx]
        va, vb = F.normalize(fa.float(), dim=-1), F.normalize(fb.float(), dim=-1)
        ga, gb = reward_gradients(judge, va, ft.float()), reward_gradients(judge, vb, ft.float())
        with torch.no_grad():
            full = judge(va, ft.float()) - judge(vb, ft.float())
        return va - vb, (ga + gb) / 2, torch.cat([ga, gb]), y.float(), full

    d_f, gp_f, gi_f, _, _ = prep("train", n_fit)
    bases = fit_bases(gi_f, d_f, gp_f, max(KS))
    d, gp, _, y, full = prep("test")
    lin = (gp * d).sum(-1)
    return {"n_fit_pairs": n_fit, "n_test_pairs": int(len(y)),
            "full_acc": float(((full > 0).float() == y).float().mean()),
            "linearized_full_acc": float(((lin > 0).float() == y).float().mean()),
            "by_basis": evaluate(bases, d, gp, gp_f.mean(0), y, full)}


def main() -> None:
    """Run the PickScore and MLP-judge comparisons, write results.json, and print per-basis tables."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--features", default=PILOT_FEATURES, help="CLIP-L features (default: the 30k pilot subset)")
    ap.add_argument("--reward-dir", default="outputs/reward", help="heads from train_reward.py")
    ap.add_argument("--pickscore-emb", default="outputs/pickscore/emb_pickscore.npz",
                    help="cache written by pickscore_geometry.py --comparison (needs the teammate comparison file)")
    ap.add_argument("--out", default="outputs/discriminative")
    args = ap.parse_args()
    require(args.pickscore_emb, hint="run scripts/pickscore_geometry.py --comparison <file> first")
    require(resolve(args.features) / "image_features.npz", hint="run scripts/make_feature_subset.py first")
    require(resolve(args.reward_dir) / "mlp_medium.pt", hint="run scripts/train_reward.py first")
    global OUT
    OUT = resolve(args.out)
    OUT.mkdir(parents=True, exist_ok=True)
    res = {"pickscore": pickscore(resolve(args.pickscore_emb))}
    print("pickscore done", flush=True)
    res["ours_mlp"] = ours(resolve(args.features), resolve(args.reward_dir))
    (OUT / "results.json").write_text(json.dumps(res, indent=2))
    for model in ("pickscore", "ours_mlp"):
        r = res[model]
        print(f"\n{model}: full acc {r['full_acc']:.3f}")
        for metric in ("aware_human", "aware_agree_full", "free_human"):
            print(f"  {metric:17s} " + "  ".join(f"k={k:<4}" for k in KS))
            for b, rows in r["by_basis"].items():
                print(f"  {b:17s} " + "  ".join(f"{rows[k][metric]:.3f} " if k in rows else "  -    " for k in KS))


if __name__ == "__main__":
    main()
