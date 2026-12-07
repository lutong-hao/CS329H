"""Experiment A: what does PickScore's H = E[g gᵀ] look like? (CPU, ~1 min)

    uv run --project reward_model python analysis/pickscore_geometry/geometry.py

PickScore is s(prompt, image) = T * <t(prompt), v(image)> with unit CLIP-H embeddings,
so its image-side gradient is T * (t - <t,v> v): the prompt embedding, projected onto
the sphere's tangent plane at v. Questions:

A1  How concentrated is H? Is its top direction just the mean gradient (a shared
    "quality" ruler that ignores the prompt)?
A2  How much of PickScore's ranking does that shared direction carry, compared with the
    prompt-specific remainder t - m? (318 Pick-a-Pic validation_unique pairs, ties dropped;
    PickScore never trained on these prompts.)
A3  If we keep only the top-k directions of a basis, how much ranking accuracy is left?
    Bases: H (what the distillation uses), PCA of pair differences, variance-weighted H
    and a "gap" basis. 5 random 2-fold splits of the 318 pairs; the fit half also
    uses unlabeled within-prompt pairs from the comparison images.
A4  Teacher check: does PickScore prefer SDXL over SD1.5 (and SFT) on the comparison
    images, with the full score and with the shared direction alone?

m (the shared direction) = mean text embedding over 5,000 train prompts, not fitted on
evaluation pairs. Writes results/geometry.json.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import RESULTS, complete_prompts, eig_desc, load, second_moment, tangent_grad, write_json  # noqa: E402

KS = [1, 2, 4, 8, 16, 32, 64, 128]


def spectrum(M):
    """Share of E[x xᵀ] on the top direction, the mean vector's share, k for 50/80/90%."""
    H = second_moment(M)
    ev, _ = eig_desc(H)
    m = M.double().mean(0)
    evc, _ = eig_desc(H - torch.outer(m, m))
    k = lambda ev_, x: int((torch.cumsum(ev_, 0) / ev_.sum() < x).sum()) + 1  # noqa: E731
    return {"top1_share": float(ev[0] / ev.sum()), "mean_vector_share": float(m @ m / H.trace()),
            "k_50_80_90": [k(ev, .5), k(ev, .8), k(ev, .9)],
            "centered_k_50_80_90": [k(evc, .5), k(evc, .8), k(evc, .9)]}


def acc(s, y):
    """Share of pairs where the sign of score difference ``s`` agrees with label ``y`` (1 = A won)."""
    return float(((s > 0).double() == y).double().mean())


def rank_tests(e, m):
    """A1/A2: accuracy of the full score, the shared direction m, the prompt-specific part and controls."""
    d = e.va - e.vb
    perm = torch.randperm(len(e.y), generator=torch.Generator().manual_seed(0))
    V, Tt = torch.cat([e.va, e.vb]), torch.cat([e.t_val, e.t_val])
    g = tangent_grad(e.T, Tt, V)
    ev, U = eig_desc(second_moment(g))
    u1 = U[:, 0] * torch.sign(g.mean(0) @ U[:, 0])
    full = (e.t_val * d).sum(-1)
    gm = g.mean(0)
    return {
        "acc_full": acc(full, e.y),
        "acc_shared_direction_only": acc(d @ m, e.y),
        "acc_prompt_specific_only": acc(((e.t_val - m) * d).sum(-1), e.y),
        "acc_shuffled_prompt": acc((e.t_val[perm] * d).sum(-1), e.y),
        "acc_image_H_u1_ruler": acc(d @ u1, e.y),
        "image_H": {"top1_share": float(ev[0] / ev.sum()),
                    "mean_grad_share": float(gm @ gm / second_moment(g).trace()),
                    "cos_u1_mean_grad": float(u1 @ gm / gm.norm())},
    }


def sqrtm_psd(S, shrink=1e-3):
    """Square root of a PSD matrix after shrinking its spectrum toward the mean eigenvalue."""
    ev, U = torch.linalg.eigh(S)
    ev = ev.clamp_min(0) + shrink * ev.clamp_min(0).mean()
    return (U * ev.sqrt()) @ U.T


def top(M, k):
    """Top-k eigenvectors of M as columns."""
    return eig_desc(M)[1][:, :k]


def fit_bases(g_img, d, g_pair, kmax):
    """The four bases of A3 (H, PCA of pair differences, whitened H "VW", gap-weighted "GAP"), kmax columns each."""
    H = second_moment(g_img)
    D = torch.cat([d, -d])
    S = second_moment(D)
    R = sqrtm_psd(S)
    vw, _ = torch.linalg.qr(R @ top(R @ H @ R, kmax))
    delta = (g_pair * d).sum(-1, keepdim=True)
    A = (g_pair * delta).T @ d / len(d)
    return {"H": top(H, kmax), "PCA": top(S, kmax), "VW": vw, "GAP": top(A + A.T, kmax)}


def subspace_acc(e):
    """Accuracy when the prompt-aware pair gap g·d is restricted to span(B[:, :k])."""
    d_v = e.va - e.vb
    gp_v = (tangent_grad(e.T, e.t_val, e.va) + tangent_grad(e.T, e.t_val, e.vb)) / 2
    full = (e.t_val * d_v).sum(-1)
    # unlabeled within-prompt pairs of the comparison images (fit side only)
    i, j = torch.triu_indices(len(e.v_comp), len(e.v_comp), 1)
    same = torch.from_numpy(e.group)[i] == torch.from_numpy(e.group)[j]
    i, j = i[same], j[same]
    d_c = e.v_comp[i] - e.v_comp[j]
    gp_c = (tangent_grad(e.T, e.t_comp[i], e.v_comp[i]) + tangent_grad(e.T, e.t_comp[j], e.v_comp[j])) / 2
    gi_c = tangent_grad(e.T, e.t_comp, e.v_comp)
    n = len(e.y)
    runs = []
    for seed in range(5):
        perm = torch.randperm(n, generator=torch.Generator().manual_seed(seed))
        for fit, test in ((perm[:n // 2], perm[n // 2:]), (perm[n // 2:], perm[:n // 2])):
            g_img = torch.cat([gi_c, tangent_grad(e.T, e.t_val[fit], e.va[fit]),
                               tangent_grad(e.T, e.t_val[fit], e.vb[fit])])
            bases = fit_bases(g_img, torch.cat([d_c, d_v[fit]]), torch.cat([gp_c, gp_v[fit]]), max(KS))
            run = {}
            for name, B in bases.items():
                run[name] = {}
                for k in KS:
                    Bk = B[:, :k]
                    aware = ((gp_v[test] @ Bk) * (d_v[test] @ Bk)).sum(-1)
                    run[name][k] = {"aware_human": acc(aware, e.y[test]),
                                    "aware_agree_full": float(((aware > 0) == (full[test] > 0)).double().mean())}
            runs.append(run)
    avg = {b: {str(k): {m: float(np.mean([r[b][k][m] for r in runs])) for m in runs[0][b][k]} for k in KS}
           for b in runs[0]}
    return {"n_unlabeled_fit_pairs": int(len(d_c)), "n_test_pairs_per_fold": n // 2,
            "full_acc": acc(full, e.y), "by_basis": avg}


def teacher_check(e, m):
    """A4: how often SDXL / SFT images beat SD1.5 (and SDXL beats SFT), with the full score and with m alone."""
    def win(s, groups, a, b):
        """Mean over prompts of the share of (a, b) image pairs where a scores higher."""
        return float(np.mean([(s[g[a]][:, None] > s[g[b]][None, :]).mean() for g in groups.values()]))

    groups = complete_prompts(e)
    full = (e.t_comp * e.v_comp).sum(-1).numpy()
    shared = (e.v_comp @ m).numpy()
    pairs = (("sdxl", "sd15"), ("sft", "sd15"), ("sdxl", "sft"))
    mean = {k: float(e.T * np.mean([full[g[k]].mean() for g in groups.values()])) for k in ("sdxl", "sd15", "sft")}
    return {"n_prompts": len(groups), "mean_pickscore": mean,
            **{name: {f"{a}>{b}": win(s, groups, a, b) for a, b in pairs}
               for name, s in (("full", full), ("shared_direction_only", shared))}}


def main():
    """Run A1-A4 and write results/geometry.json."""
    import argparse
    argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter).parse_args()
    e = load()
    m = e.t_train.mean(0)
    res = {"text_side_spectrum": spectrum(e.t_train), **rank_tests(e, m),
           "teacher_check": teacher_check(e, m), "subspace_accuracy": subspace_acc(e)}
    write_json(RESULTS / "geometry.json", res)
    sa = res["subspace_accuracy"]
    print({k: v for k, v in res.items() if k != "subspace_accuracy"})
    print("accuracy inside top-k directions (aware_human):")
    for b, rows in sa["by_basis"].items():
        print(f"  {b:4s} " + " ".join(f"{rows[str(k)]['aware_human']:.3f}" for k in KS))


if __name__ == "__main__":
    main()
