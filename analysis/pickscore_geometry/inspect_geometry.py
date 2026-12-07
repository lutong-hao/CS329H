"""Check the rank-1 claim on a real geometry.pt (1280-d pre-projection features). CPU, seconds.

    uv run --project reward_model python analysis/pickscore_geometry/inspect_geometry.py <run dir with geometry.pt>

The CPU experiments here use unit post-projection embeddings; the pipeline uses the
1280-d pooled feature before PickScore's projection. This reads the frozen bank a run
already saved (no models, no GPU) and reports, per prompt, how much of H_c sits on its
top eigenvalue, plus the trace scale of each metric option. Writes
<run>/rh-geometry-inspection.json.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from sinkhorn import metric_roots  # noqa: E402


def inspect(bank: dict) -> dict:
    """Rank of per-prompt H_c, within-prompt gradient cosines, global H shares and each metric's trace."""
    hc = bank["Hc"].double()
    ev = torch.linalg.eigvalsh((hc + hc.transpose(-1, -2)) / 2).clamp_min(0)
    share = ev[:, -1] / ev.sum(-1).clamp_min(1e-30)
    out = {"prompts": int(hc.shape[0]), "k": int(hc.shape[-1]),
           "feature_dimension": int(bank["U"].shape[0]),
           "local_top1_share": {"median": float(share.median()), "min": float(share.min()),
                                "mean": float(share.mean())}}
    if "gradients" in bank:
        g = bank["gradients"].double()                       # [prompts, anchors, d]
        cos = torch.nn.functional.cosine_similarity(g[:, :1], g[:, 1:], dim=-1)
        out["within_prompt_gradient_cosine"] = {"median": float(cos.median()), "min": float(cos.min())}
        flat = g.flatten(0, 1)
        H = flat.T @ flat / len(flat)
        evh = torch.linalg.eigvalsh(H).flip(0).clamp_min(0)
        m = flat.mean(0)
        out["global_H"] = {"top1_share": float(evh[0] / evh.sum()),
                           "mean_gradient_share": float(m @ m / H.trace())}
    for kind in ("local", "global", "mix", "subspace"):
        r = metric_roots(hc, kind).double()
        m = r @ r
        tr = m.diagonal(dim1=-2, dim2=-1).sum(-1)
        top = torch.linalg.eigvalsh((m + m.transpose(-1, -2)) / 2)[:, -1]
        out[f"metric_{kind}"] = {"mean_trace": float(tr.mean()), "median_top1_share": float((top / tr).median())}
    return out


def main():
    """Inspect <run>/geometry.pt and write <run>/rh-geometry-inspection.json."""
    import argparse
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run", type=Path, help="a distillation run folder that holds geometry.pt")
    run = ap.parse_args().run
    if not (run / "geometry.pt").exists():
        sys.exit(f"error: missing {run / 'geometry.pt'}\n  -> pass a run folder written by the distillation pipeline")
    bank = torch.load(run / "geometry.pt", map_location="cpu", weights_only=False)
    result = inspect(bank)
    (run / "rh-geometry-inspection.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
