# Training snapshot overview

These files are derived from the sanitized bundle; original artifacts are unchanged. OT and DPO scalar losses use separate objectives and must not be compared as quality scores.

| Method | Training updates | Clipped | Median norm | Final evaluation |
|---|---:|---:|---:|---|
| Diffusion DPO | 250/250 (configured updates recorded) | 100.0% | 17.7 | pending or not present in this snapshot |
| Selective OT λ=0.01 | 250/250 (configured updates recorded) | 100.0% | 125 | complete |
| Selective OT λ=0.005 | 84/250 (partial training trace) | 100.0% | 77.8 | pending or not present in this snapshot |

`summary.csv` contains final-step evaluation values only when present and complete. `evaluations.csv` lists every available evaluation separately with its checkpoint step and status. A completed benchmark evaluation is not a completed final evaluation.

Clipping frequency alone does not diagnose optimization failure. The paired fixed-batch clipping diagnostic measures actual parameter updates and losses before/after them.

![Training curves](training-curves.png)
