# Controlled 512px OT: December 4, 2026

The [published experiment](../../experiments/spot512/README.md) completed 32
updates on 128 training prompts with 16 differentiated SD1.5 images per prompt.
Four prompts contribute to each update. SDXL-family teacher images were reused.

## Main result

On 96 development prompts × four paired seeds, mean PickScore increased by
**0.0076434**, with a prompt-bootstrap 95% interval **[0.0065278, 0.0088358]**.
94 of 96 prompt means improved; 89.58% of paired images had a higher score.
These are small changes and do not establish noticeable visual improvement.
See `final-summary.json` and `heldout-evaluation.json`.

All 32 accepted updates decreased the checked batch OT-plus-preservation loss
and passed drift limits; two initial candidate steps required backtracking.
The final trained-checkpoint directional derivative check reached 0.20% relative
error. A fresh exported adapter reload reproduced images/features exactly in
the tested two-seed GPU probe when the timestep gate was preserved.

The full-ten-step parameter gradient had a median norm 45.27 times the gated
final-two-step gradient in an eight-image/four-prompt matched diagnostic.
Local `H_c` remained nearly rank one; no inverse of `H_c` is used. The primary
result uses local geometry, rank-64 global `U`, and preservation coefficient
0.01. It does not incorporate pooled geometry or the weighted-target pilot.

## Learning trajectory

![Fixed training prompts and per-update reward changes](learning-curve.png)

This curve reconstructs scores from saved features; it required no new GPU
sampling. The fixed eight **training** guard prompts rise smoothly from zero
gain to +0.015729. The mean increases on 31 of 32 updates, with a negligible
remaining dip, and flattens late. On each update's own changing training batch,
29 updates improve PickScore and three reduce it even though all decrease the
combined objective. The last four updates also follow a learning-rate reduction.

The full development set was measured only at the final checkpoint. A smooth
training curve is not evidence of a smooth held-out trajectory. Raw values and
the reconstruction audit are in `learning-curve.json`; [PDF](learning-curve.pdf).

## Comparison limits

| Experiment | Resolution | Training prompts / updates | Development PickScore gain [95% CI] |
|---|---|---|---|
| Earlier diffusion DPO | 256px | 1,000 / 250 | +0.01382 [0.00119, 0.02588] |
| Earlier OT | 256px | 1,000 / 250 | +0.01254 [-0.00105, 0.02578] |
| Controlled OT here | 512px | 128 / 32 | +0.00764 [0.00653, 0.00884] |

The earlier matched 200-prompt DPO-minus-OT difference was +0.00128
[-0.01260, +0.01487], which does not establish a reward winner. The new result
uses different resolution, prompts, exposure, and adapter activation and cannot
establish superiority over DPO. No matched 512px DPO experiment is included.

PickScore is both the training preference model and the evaluator. Development
prompts were excluded from this run's fitting but examined in earlier work;
they are not an untouched final test. Intervals describe prompt variation for
one trained adapter, not training-seed variability. The training subset was
text-reviewed and is not representative of all original 1,000 prompts. Gradient
outliers and teacher banks with unfavorable preference directions remain.

This publication includes source, tests, compact numeric results, and plots.
It excludes images, tensor caches, trained weights/optimizer binaries, cloud
launch scripts, credentials, and machine-specific connection details. The
original binary artifacts are retained separately for continuation.
