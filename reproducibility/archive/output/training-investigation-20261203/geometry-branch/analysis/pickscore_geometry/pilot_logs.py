"""Summarize the four OT pilots' training logs (CPU, seconds; reads results/training-artifacts).

    python analysis/pickscore_geometry/pilot_logs.py

Per run: median transport, raw/weighted preservation, gradient norm and clipped share,
the teacher - original-student PickScore gap, and the logged training PickScore gain in
the first and last quarter of updates. Writes results/pilot_logs.json.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from common import RESULTS, write_json  # noqa: E402

RUNS = HERE.parents[1] / "results/training-artifacts"
NAMES = ("generated-pilot", "generated-pilot-lr1e-5", "generated-pilot-lr1e-5-pres1e-2",
         "generated-pilot-lr1e-5-pres1e-2-u1000")


def summarize(run: Path) -> dict:
    cfg = json.loads((run / "train-config.json").read_text())
    rows = [json.loads(line) for line in (run / "train.jsonl").read_text().splitlines() if line.strip()]
    col = lambda k: np.array([r[k] for r in rows], dtype=float)  # noqa: E731
    n = len(rows)
    gn = col("grad_norm")
    w = cfg["preservation_weight"]
    return {
        "updates": n, "learning_rate": cfg["learning_rate"], "preservation_weight": w,
        "median_transport": float(np.median(col("transport"))),
        "median_raw_preservation": float(np.median(col("preservation"))),
        "median_weighted_preservation": float(np.median(w * col("preservation"))),
        "median_grad_norm": float(np.median(gn)), "p99_grad_norm": float(np.percentile(gn, 99)),
        "clipped_fraction": float((gn > cfg["max_grad_norm"]).mean()),
        "median_teacher_minus_original_pickscore": float(np.median(col("teacher_pickscore") - col("original_pickscore"))),
        "mean_gain_first_quarter": float(col("pickscore_gain")[: n // 4].mean()),
        "mean_gain_last_quarter": float(col("pickscore_gain")[-(n // 4):].mean()),
        "predicted_transport_0.28_gap2_over_k": float(0.28 * np.median(col("teacher_pickscore") - col("original_pickscore")) ** 2 / cfg["rank"]),
    }


def main():
    res = {name: summarize(RUNS / name) for name in NAMES}
    write_json(RESULTS / "pilot_logs.json", res)
    for name, r in res.items():
        print(name, {k: round(v, 4) if isinstance(v, float) else v for k, v in r.items()})


if __name__ == "__main__":
    main()
