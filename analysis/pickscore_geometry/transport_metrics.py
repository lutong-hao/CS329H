"""Experiment B/C: which transport metric does the distillation actually optimize? (CPU, ~1 min)

    uv run --project reward_model python analysis/pickscore_geometry/transport_metrics.py

Uses the distillation pipeline's `Transport` (copied in sinkhorn.py; debiased Sinkhorn,
epsilon 0.05, cost (z-z')ᵀ M (z-z') / k) on real PickScore embeddings of Lutong's
comparison images: 45 prompts x (4 SDXL, 4 SD1.5, 4 SFT). Prompts are split in half;
U_k is fitted on gradients from the fit half (+ the 636 validation images) and every
number below is measured on the other half.

B   Rank of the per-prompt local metric H_c = mean_l g_l g_lᵀ (projected onto U_k), for
    the anchor sets the pipeline can use: 2 teacher images (cached-comparison path),
    4 teacher + 4 student (balanced path), and 64 random images (an upper bound on
    "more anchors"). Claim: rank ~1 for any anchors, because PickScore's gradient at
    every image of a prompt is ~T * t(prompt).

C1  For each metric, the OT cost between SD1.5 and SDXL images of the same prompt, and
    how much of it the PickScore gap explains. Metrics (all scaled to the same trace):
      local    H_c (the current pipeline)
      global   U_kᵀ H U_k (one metric for all prompts; full rank on U_k)
      mix      0.5 local + 0.5 global
      subspace (tr/k) I on U_k (plain Euclidean inside the subspace)
C2  Does the metric's feature gradient at the student point uphill on PickScore, and
    toward the teacher? cos(-∇OT, ∇s) and cos(-∇OT, teacher mean - student).
C3  Size of the matching signal: transport value and gradient norm against the squared
    PickScore gap, for k = 16, 64, 128 (the cost is divided by k).

Writes results/transport_metrics.json.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from common import RESULTS, complete_prompts, eig_desc, load, second_moment, score, tangent_grad, write_json  # noqa: E402
from sinkhorn import Transport, psd_root  # noqa: E402

METRICS = ("local", "global", "mix", "subspace")


def top_share(M):
    """Share of the trace on the largest eigenvalue."""
    ev = torch.linalg.eigvalsh((M + M.T) / 2).clamp_min(0)
    return float(ev[-1] / ev.sum())


def metric(kind, hc, Hk):
    """All metrics share the trace scale of the global metric (mean of H_c over prompts = U_kᵀ H U_k)."""
    k = Hk.shape[0]
    if kind == "local":
        return hc
    if kind == "global":
        return Hk
    if kind == "mix":
        return 0.5 * hc + 0.5 * Hk
    if kind == "subspace":
        return torch.eye(k, dtype=Hk.dtype) * Hk.trace() / k
    raise ValueError(kind)


def setup(e, seed=0):
    """Split the complete prompts in half; fit H and its eigenbasis U on the fit half + validation images."""
    groups = complete_prompts(e)
    gids = np.array(sorted(groups))
    rng = np.random.default_rng(seed)
    rng.shuffle(gids)
    fit, test = gids[: len(gids) // 2], gids[len(gids) // 2:]
    fit_idx = np.concatenate([np.concatenate(list(groups[g].values())) for g in fit])
    g_fit = torch.cat([tangent_grad(e.T, e.t_comp[fit_idx], e.v_comp[fit_idx]),
                       tangent_grad(e.T, e.t_val, e.va), tangent_grad(e.T, e.t_val, e.vb)])
    ev, U = eig_desc(second_moment(g_fit))
    return groups, test, ev, U, second_moment(g_fit)


def exp_b(e, groups, test, U, k=64):
    """B: top-eigenvalue share of per-prompt H_c on U_k for three anchor sets, on the held-out prompts."""
    Uk = U[:, :k]
    rng = np.random.default_rng(1)
    out = {"teacher_2": [], "balanced_4_4": [], "random_64": [], "cos_top_eigvec_vs_prompt_text": []}
    pool = torch.cat([e.va, e.vb, e.v_comp])
    for gid in test:
        g = groups[gid]
        t = e.t_comp[g["sdxl"][0]]
        for name, V in (("teacher_2", e.v_comp[g["sdxl"][:2]]),
                        ("balanced_4_4", e.v_comp[np.r_[g["sdxl"], g["sd15"]]]),
                        ("random_64", pool[rng.choice(len(pool), 64, replace=False)])):
            G = tangent_grad(e.T, t.expand(len(V), -1), V)
            out[name].append(top_share(second_moment(G @ Uk)))
            if name == "balanced_4_4":
                full = second_moment(G)
                out["cos_top_eigvec_vs_prompt_text"].append(abs(float(eig_desc(full)[1][:, 0] @ t)))
    return {name: {"median": float(np.median(v)), "min": float(np.min(v))} for name, v in out.items()} | {
        "what": "share of trace on the top eigenvalue of per-prompt H_c on U_64 (cos row: full 1024-d)",
        "n_prompts": int(len(test)), "k": k}


def ot_terms(e, groups, gid, Uk, Hk, kind, n_student=4, n_teacher=4, transport=None):
    """OT loss, PickScore gap, gradient norm and descent-direction cosines for one prompt under one metric."""
    g = groups[gid]
    t = e.t_comp[g["sdxl"][0]]
    teacher = e.v_comp[g["sdxl"][:n_teacher]]
    student = e.v_comp[g["sd15"][:n_student]]
    # pipeline-style H_c: balanced anchors (4 teacher + 4 student) projected onto U_k
    A = torch.cat([e.v_comp[g["sdxl"]], e.v_comp[g["sd15"]]])
    G = tangent_grad(e.T, t.expand(len(A), -1), A) @ Uk
    hc = second_moment(G)
    M = metric(kind, hc, Hk)
    geometry = {"U": Uk.float(), "root": psd_root(M).float()[None]}
    x = student.float().clone().requires_grad_(True)
    loss = transport(x[None], teacher.float()[None], geometry, torch.tensor([0]))
    (grad,) = torch.autograd.grad(loss, x)
    gap = float(score(e.T, t, teacher).mean() - score(e.T, t, student).mean())
    s_grad = tangent_grad(e.T, t.expand(len(student), -1), student).float()
    to_teacher = (teacher.mean(0) - student).float()
    cos = lambda a, b: float(torch.nn.functional.cosine_similarity(a.flatten(), b.flatten(), 0))  # noqa: E731
    # project the descent direction on the tangent plane (features live on the sphere)
    d = -grad
    d = d - (d * student.float()).sum(-1, keepdim=True) * student.float()
    return {"loss": float(loss), "gap": gap, "grad_norm": float(grad.norm()),
            "cos_descent_vs_reward_grad": cos(d, s_grad), "cos_descent_vs_to_teacher": cos(d, to_teacher)}


def exp_c(e, groups, test, U, H):
    """C1-C3 for k = 16, 64, 128, plus the 2-vs-2 / 4-vs-4 sample-count check."""
    transport = Transport(0.05)
    out = {}
    for k in (16, 64, 128):
        Uk = U[:, :k]
        Hk = Uk.T @ H @ Uk
        rows = {kind: [ot_terms(e, groups, gid, Uk, Hk, kind, transport=transport) for gid in test] for kind in METRICS}
        res = {}
        for kind, r in rows.items():
            loss = np.array([x["loss"] for x in r])
            gap = np.array([x["gap"] for x in r])
            res[kind] = {
                "median_loss": float(np.median(loss)),
                "median_gap": float(np.median(gap)),
                "median_loss_over_gap2_over_k": float(np.median(loss / (gap ** 2 / k))),
                "corr_loss_vs_gap2_across_prompts": float(np.corrcoef(loss, gap ** 2)[0, 1]),
                "median_feature_grad_norm": float(np.median([x["grad_norm"] for x in r])),
                "median_cos_descent_vs_reward_grad": float(np.median([x["cos_descent_vs_reward_grad"] for x in r])),
                "median_cos_descent_vs_to_teacher": float(np.median([x["cos_descent_vs_to_teacher"] for x in r])),
            }
        out[str(k)] = res
    # sample count: 2 vs 4 images per side (local metric, k=64); 2v2 uses images 0-1 of each method
    Uk = U[:, :64]
    Hk = Uk.T @ H @ Uk
    count = {}
    for ns, nt in ((2, 2), (4, 4)):
        r = [ot_terms(e, groups, gid, Uk, Hk, "local", ns, nt, transport) for gid in test]
        count[f"{ns}v{nt}"] = {"median_loss": float(np.median([x["loss"] for x in r])),
                               "corr_loss_vs_gap2": float(np.corrcoef([x["loss"] for x in r], [x["gap"] ** 2 for x in r])[0, 1])}
    return out, count


def main():
    """Run B and C and write results/transport_metrics.json."""
    import argparse
    argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter).parse_args()
    torch.manual_seed(0)
    e = load()
    groups, test, ev, U, H = setup(e)
    res = {"n_test_prompts": int(len(test)),
           "global_H": {"top1_share": float(ev[0] / ev.sum()),
                        **{f"top{k}_share": float(ev[:k].sum() / ev.sum()) for k in (16, 64, 128)}},
           "B_local_metric_rank": exp_b(e, groups, test, U)}
    res["C_metrics_by_k"], res["C_sample_count_local_k64"] = exp_c(e, groups, test, U, H)
    write_json(RESULTS / "transport_metrics.json", res)
    print("global H:", res["global_H"])
    print("B:", res["B_local_metric_rank"])
    for k, rows in res["C_metrics_by_k"].items():
        print(f"k={k}")
        for kind, r in rows.items():
            print(f"  {kind:9s} " + "  ".join(f"{a.replace('median_', '')}={b:.3g}" for a, b in r.items()))
    print("sample count:", res["C_sample_count_local_k64"])


if __name__ == "__main__":
    main()
