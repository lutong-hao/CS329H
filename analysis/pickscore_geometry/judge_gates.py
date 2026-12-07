"""Experiment D: offline gates a judge / metric must pass before a GPU distillation run (CPU, ~2 min).

    uv run --project reward_model python analysis/pickscore_geometry/judge_gates.py [k]

The gates are fixed in GATES below, before looking at any result. A candidate is a
judge (one or more scoring heads on image features) plus the metric the OT uses on
U_64 (k = 64 throughout, as in the pilots). Every number is on the 22-23 held-out
comparison prompts (U_64 is fit on the other half) or on the 318 Pick-a-Pic
validation_unique pairs.

  G1 accuracy     agreement with the human label on validation_unique
  G2 teacher      SDXL image beats SD1.5 image (same prompt), all 4x4 pairs
  G3 rank         effective rank (participation ratio) of the metric the OT actually uses
  G4 direction    cos(OT descent at the student, mean teacher - student)
  G5 flow         move the 4 SD1.5 features by normalized, decaying-step descent on the OT loss
                  against 2 SDXL images; measure, at equal path length, how much closer
                  they get to the 2 OTHER SDXL images of that prompt (energy distance in
                  the full PickScore space, which includes the 960 dims the cost ignores),
                  and how much PickScore they gain. "Closer to held-out teacher images" is
                  the property distillation needs; "PickScore up" alone is reward ascent.

Candidates (features are [PickScore v | CLIP-H v], unit per block):
  pickscore/local      current pipeline
  pickscore/global     one metric for all prompts
  pickscore/subspace   isotropic on U_64
  pickscore-split      PickScore as two heads (shared mean-text direction + prompt part);
                       same score, geometry from the two heads separately
  ensemble-sum/local   PickScore + CLIP-H summed into one score
  ensemble-heads/local the same two judges, geometry from each judge separately
  reward-ascent        baseline: climb PickScore directly (no teacher)
Controls (isotropic metric, same per-dimension weight as pickscore/subspace):
  random/subspace        k random directions: does the judge's U_k beat no judge?
  pca/subspace           top-k PCA directions of the same images U_k is fit on (no judge)
  pca-pickapic/subspace  top-k PCA directions of Pick-a-Pic images only (never sees SDXL/SD1.5)
  gap/subspace, vw/subspace  the judge-informed bases from experiment A (gap-weighted, whitened H)
  full1024/subspace      all 1024 PickScore dims: the ceiling for matching 2 teacher images
Pass k as the first argument (default 64); other k write results/judge_gates_k<k>.json.
G5 is also reported for reference as G5_best_possible: the 2 matched teacher images themselves
vs the 2 held-out ones (a flow can beat it by landing between the teacher images).
Repeated over 3 random prompt splits; the summary is mean (sd) of the per-split medians.
Writes results/judge_gates.json.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from common import RESULTS, complete_prompts, eig_desc, load, write_json  # noqa: E402
from geometry import fit_bases  # noqa: E402
from sinkhorn import Transport, psd_root  # noqa: E402
from transport_metrics import metric  # noqa: E402

K = 64                                 # subspace size; set from the command line in main()
STEPS, STEP0, DECAY = 80, 0.01, 0.95   # total path <= ~0.2, the median SD1.5-SDXL distance
GATES = {
    "G1_accuracy_min": 0.716,          # PickScore 0.736 minus 2 points (95% CI is about +-5 points at n = 318)
    "G2_teacher_min": 0.90,            # PickScore: 0.93
    "G3_effective_rank_min": 2.0,      # PickScore local: ~1.0
    "G4_cos_to_teacher_min": 0.20,     # PickScore local: ~0.03
    "G5_heldout_closer_min": 0.10,     # fraction of the initial held-out energy distance removed
}


def tangent(t, v):
    """Project t onto the tangent plane of the unit sphere at v."""
    return t - (t * v).sum(-1, keepdim=True) * v


def load_cliph(e):
    """Plain CLIP-H embeddings for the validation and comparison rows (data/emb_cliph_fp16.npz)."""
    z = np.load(HERE / "data/emb_cliph_fp16.npz")
    f = lambda a: torch.from_numpy(a.astype(np.float32)).double()  # noqa: E731
    t, v = f(z["t"]), f(z["v"])
    t, v = t / t.norm(dim=-1, keepdim=True), v / v.norm(dim=-1, keepdim=True)
    n = len(e.t_val)
    return {"T": float(z["T"]), "t_val": t[:n], "t_comp": t[n:], "va": v[:n], "vb": v[n:2 * n], "v_comp": v[2 * n:]}


class Judge:
    """heads(tp, tc, z) -> list of [n, 2048] gradients; score(tp, tc, z) -> [n]."""

    def __init__(self, name, kind, Tp, Tc, mean_text, w=1.0):
        """``kind`` picks the heads; Tp / Tc are the PickScore / CLIP-H logit scales, w the CLIP-H weight."""
        self.name, self.kind, self.Tp, self.Tc, self.m, self.w = name, kind, Tp, Tc, mean_text, w

    def split(self, z):
        """Split [PickScore v | CLIP-H v] features into their two 1024-d blocks."""
        return z[..., :1024], z[..., 1024:]

    def score(self, tp, tc, z):
        """Judge score of images z for prompts (tp, tc); ensembles add the weighted CLIP-H score."""
        vp, vc = self.split(z)
        s = self.Tp * (tp * vp).sum(-1)
        if self.kind.startswith("ensemble"):
            s = s + self.w * self.Tc * (tc * vc).sum(-1)
        return s

    def heads(self, tp, tc, z):
        """Per-head tangent gradients [n, 2048], the inputs to H and H_c."""
        vp, vc = self.split(z)
        zero = torch.zeros_like(vp)
        gp = self.Tp * tangent(tp, vp)
        gc = self.w * self.Tc * tangent(tc, vc)
        if self.kind == "pickscore":
            return [torch.cat([gp, zero], -1)]
        if self.kind == "pickscore-split":
            m = self.m.expand_as(tp)
            return [torch.cat([self.Tp * tangent(m, vp), zero], -1),
                    torch.cat([self.Tp * tangent(tp - m, vp), zero], -1)]
        if self.kind == "ensemble-sum":
            return [torch.cat([gp, gc], -1)]
        if self.kind == "ensemble-heads":
            return [torch.cat([gp, zero], -1), torch.cat([zero, gc], -1)]
        raise ValueError(self.kind)


def outer_mean(heads):
    """Sum over heads of E[g gᵀ]."""
    return sum(g.T @ g for g in heads) / len(heads[0])


def renorm(z):
    """Renormalize each 1024-d block of z to unit length (features live on two spheres)."""
    p, c = z[..., :1024], z[..., 1024:]
    return torch.cat([p / p.norm(dim=-1, keepdim=True), c / c.norm(dim=-1, keepdim=True)], -1)


def energy(x, y):
    """Energy distance between two point sets."""
    d = lambda a, b: torch.cdist(a, b).mean()  # noqa: E731
    return float(2 * d(x, y) - d(x, x) - d(y, y))


def participation(M):
    """Effective rank of a PSD matrix: (sum ev)^2 / sum ev^2."""
    ev = torch.linalg.eigvalsh((M + M.T) / 2).clamp_min(0)
    return float(ev.sum() ** 2 / (ev ** 2).sum())


def run(seed: int, verbose: bool) -> dict:
    """Evaluate every candidate on one random prompt split (seed) and return its gate values."""
    torch.manual_seed(seed)
    e = load()
    c = load_cliph(e)
    Z = lambda vp, vc: torch.cat([vp, vc], -1)  # noqa: E731
    z_comp, z_va, z_vb = Z(e.v_comp, c["v_comp"]), Z(e.va, c["va"]), Z(e.vb, c["vb"])
    m = e.t_train.mean(0)
    groups = complete_prompts(e)
    gids = np.array(sorted(groups))
    np.random.default_rng(seed).shuffle(gids)
    fit, test = gids[: len(gids) // 2], gids[len(gids) // 2:]
    fit_idx = np.concatenate([np.concatenate(list(groups[g].values())) for g in fit])
    transport = Transport(0.05)

    candidates = [("pickscore/local", "pickscore", "local"), ("pickscore/global", "pickscore", "global"),
                  ("pickscore/subspace", "pickscore", "subspace"), ("pickscore-split/local", "pickscore-split", "local"),
                  ("ensemble-sum/local", "ensemble-sum", "local"), ("ensemble-heads/local", "ensemble-heads", "local"),
                  ("reward-ascent", "pickscore", None),
                  ("random/subspace", "pickscore", "random"), ("pca/subspace", "pickscore", "pca"),
                  ("pca-pickapic/subspace", "pickscore", "pca-pickapic"),
                  ("gap/subspace", "pickscore", "gap"), ("vw/subspace", "pickscore", "vw"),
                  ("full1024/subspace", "pickscore", "full")]
    gen = torch.Generator().manual_seed(seed)
    fit_images = torch.cat([z_comp[fit_idx], z_va, z_vb])[:, :1024]
    pick_images = torch.cat([z_va, z_vb])[:, :1024]   # no SDXL / SD1.5 images at all
    # judge-informed bases from experiment A, fit on the same data (fit prompts + validation pairs)
    vp_fit, tp_fit = e.v_comp[fit_idx], e.t_comp[fit_idx]
    i, j = torch.triu_indices(len(fit_idx), len(fit_idx), 1)
    same = torch.from_numpy(e.group[fit_idx])[i] == torch.from_numpy(e.group[fit_idx])[j]
    i, j = i[same], j[same]
    gpair = lambda t, a, b: (e.T * tangent(t, a) + e.T * tangent(t, b)) / 2  # noqa: E731
    d_fit = torch.cat([vp_fit[i] - vp_fit[j], e.va - e.vb])
    g_fit = torch.cat([gpair(tp_fit[i], vp_fit[i], vp_fit[j]), gpair(e.t_val, e.va, e.vb)])
    g_img = torch.cat([e.T * tangent(tp_fit, vp_fit), e.T * tangent(e.t_val, e.va), e.T * tangent(e.t_val, e.vb)])
    bases = fit_bases(g_img, d_fit, g_fit, K)
    pad = lambda Q: torch.cat([Q, torch.zeros(1024, Q.shape[1], dtype=Q.dtype)], 0)  # noqa: E731
    controls = {"random": pad(torch.linalg.qr(torch.randn(1024, K, generator=gen, dtype=torch.float64))[0]),
                "pca": pad(eig_desc(fit_images.T @ fit_images / len(fit_images))[1][:, :K]),
                "pca-pickapic": pad(eig_desc(pick_images.T @ pick_images / len(pick_images))[1][:, :K]),
                "full": pad(torch.eye(1024, dtype=torch.float64)),
                "gap": pad(bases["GAP"]), "vw": pad(bases["VW"])}
    w_dim = None   # per-dimension weight of pickscore/subspace, reused by the controls
    out = {"gates": GATES, "k": K, "n_test_prompts": int(len(test)),
           "flow": {"steps": STEPS, "first_step": STEP0, "decay": DECAY}, "candidates": {}}
    for name, kind, mkind in candidates:
        J = Judge(name, kind, e.T, c["T"], m)
        # G1, G2: properties of the score
        s_a, s_b = J.score(e.t_val, c["t_val"], z_va), J.score(e.t_val, c["t_val"], z_vb)
        acc = float(((s_a > s_b).double() == e.y).double().mean())
        sc = J.score(e.t_comp, c["t_comp"], z_comp)
        teach = float(np.mean([(sc[g["sdxl"]][:, None] > sc[g["sd15"]][None]).double().mean() for g in groups.values()]))
        # U_64 from judge-head gradients on fit prompts + validation images
        H = outer_mean([torch.cat(p) for p in zip(
            J.heads(e.t_comp[fit_idx], c["t_comp"][fit_idx], z_comp[fit_idx]),
            J.heads(e.t_val, c["t_val"], z_va), J.heads(e.t_val, c["t_val"], z_vb))])
        Uk = eig_desc(H)[1][:, :K]
        Hk = Uk.T @ H @ Uk
        if kind == "pickscore" and w_dim is None:
            w_dim = float(Hk.trace()) / K
        if mkind in controls:
            Uk = controls[mkind]
        # accuracy using only U_64 (block-wise linear judges: score of the projected feature)
        proj = lambda z: renorm(z @ Uk @ Uk.T + 1e-12)  # noqa: E731
        acc_k = float(((J.score(e.t_val, c["t_val"], proj(z_va)) > J.score(e.t_val, c["t_val"], proj(z_vb))).double() == e.y).double().mean())
        rows = []
        for gid in test:
            g = groups[gid]
            i0 = g["sdxl"][0]
            tp, tc = e.t_comp[i0], c["t_comp"][i0]
            teacher, held, student = z_comp[g["sdxl"][:2]], z_comp[g["sdxl"][2:]], z_comp[g["sd15"]]
            A = torch.cat([z_comp[g["sdxl"]], z_comp[g["sd15"]]])
            hc = outer_mean([h @ Uk for h in J.heads(tp.expand(len(A), -1), tc.expand(len(A), -1), A)])
            if mkind in controls:   # cost = (2 w / 64) |dz|^2 on the subspace, whatever its size
                kk = Uk.shape[1]
                M = torch.eye(kk, dtype=torch.float64) * w_dim * kk / K
            else:
                M = metric(mkind or "local", hc, Hk)
            row = {"rank": participation(M)}
            geometry = {"U": Uk.float(), "root": psd_root(M).float()[None]}

            def ot_grad(x):
                """Gradient of the OT loss to the 2 matched teacher images, w.r.t. features x."""
                x = x.float().clone().requires_grad_(True)
                loss = transport(x[None], teacher.float()[None], geometry, torch.tensor([0]))
                return torch.autograd.grad(loss, x)[0].double()

            def descent(x):
                """Tangent descent direction of the candidate's loss (or PickScore ascent for reward-ascent)."""
                if mkind is None:   # reward ascent on PickScore
                    return J.heads(tp.expand(len(x), -1), tc.expand(len(x), -1), x)[0]
                d = -ot_grad(x)
                p, q = d[:, :1024], d[:, 1024:]
                return torch.cat([tangent_v(p, x[:, :1024]), tangent_v(q, x[:, 1024:])], -1)

            d0 = descent(student)
            to_t = (teacher.mean(0) - student)
            row["cos_to_teacher"] = float(torch.nn.functional.cosine_similarity(d0[:, :1024].flatten(), to_t[:, :1024].flatten(), 0))
            x = student.clone()
            ed0 = energy(x[:, :1024], held[:, :1024])
            s0 = float(e.T * (tp * x[:, :1024]).sum(-1).mean())
            for step in range(STEPS):
                d = descent(x)
                x = renorm(x + STEP0 * DECAY ** step * d / d.norm().clamp_min(1e-12) * np.sqrt(len(x)))
            row["heldout_closer"] = (ed0 - energy(x[:, :1024], held[:, :1024])) / ed0
            row["heldout_closer_floor"] = (ed0 - energy(teacher[:, :1024], held[:, :1024])) / ed0
            row["pickscore_gain"] = float(e.T * (tp * x[:, :1024]).sum(-1).mean()) - s0
            row["start_gap"] = float(e.T * (tp * teacher[:, :1024]).sum(-1).mean()) - s0
            rows.append(row)
        med = lambda key: float(np.median([r[key] for r in rows]))  # noqa: E731
        res = {"G1_accuracy": acc, "accuracy_inside_U64": acc_k, "G2_teacher": teach,
               "G3_effective_rank": med("rank"), "G4_cos_to_teacher": med("cos_to_teacher"),
               "G5_heldout_closer": med("heldout_closer"), "pickscore_gain_after_flow": med("pickscore_gain"),
               "start_gap": med("start_gap"), "G5_best_possible": med("heldout_closer_floor")}
        res["passes"] = {
            "G1": res["G1_accuracy"] >= GATES["G1_accuracy_min"], "G2": res["G2_teacher"] >= GATES["G2_teacher_min"],
            "G3": res["G3_effective_rank"] >= GATES["G3_effective_rank_min"],
            "G4": res["G4_cos_to_teacher"] >= GATES["G4_cos_to_teacher_min"],
            "G5": res["G5_heldout_closer"] >= GATES["G5_heldout_closer_min"]}
        out["candidates"][name] = res
        if verbose:
            print(f"{name:22s} " + "  ".join(f"{k.split('_', 1)[-1] if k[0] == 'G' else k}={v:.3f}" for k, v in res.items() if isinstance(v, float))
              + "  pass=" + "".join("Y" if v else "." for v in res["passes"].values()))
    return out


SEEDS = (0, 1, 2)


def main():
    """Run all candidates on 3 prompt splits, print the summary and write results/judge_gates*.json."""
    global K
    import argparse
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("k", nargs="?", type=int, default=64, help="subspace size (default 64)")
    K = ap.parse_args().k
    runs = [run(s, verbose=(s == 0)) for s in SEEDS]
    keys = [k for k, v in runs[0]["candidates"]["pickscore/local"].items() if isinstance(v, float)]
    summary = {}
    for name in runs[0]["candidates"]:
        vals = {k: [r["candidates"][name][k] for r in runs] for k in keys}
        summary[name] = {k: {"mean": float(np.mean(v)), "sd": float(np.std(v))} for k, v in vals.items()}
        summary[name]["passes_all_seeds"] = {g: all(r["candidates"][name]["passes"][g] for r in runs)
                                             for g in runs[0]["candidates"][name]["passes"]}
    print(f"\nmean over prompt splits {SEEDS} (sd)")
    for name, r in summary.items():
        print(f"{name:22s} " + "  ".join(f"{k.split('_', 1)[-1] if k[0] == 'G' else k}={r[k]['mean']:.3f}({r[k]['sd']:.3f})"
                                       for k in ("G3_effective_rank", "G4_cos_to_teacher", "G5_heldout_closer",
                                                 "pickscore_gain_after_flow"))
              + "  pass=" + "".join("Y" if v else "." for v in r["passes_all_seeds"].values()))
    write_json(RESULTS / ("judge_gates.json" if K == 64 else f"judge_gates_k{K}.json"), {"gates": GATES, "k": K, "seeds": list(SEEDS), "summary": summary,
                                              "per_seed": runs})


def tangent_v(d, v):
    """Project direction d onto the tangent plane of the unit sphere at v."""
    return d - (d * v).sum(-1, keepdim=True) * v


if __name__ == "__main__":
    main()
