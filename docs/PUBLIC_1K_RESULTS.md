# Public-data comparison: debugging handoff

The [artifact bundle](../results/public1k-debug-2026-12-03/README.md) records a
point-in-time snapshot. Its manifest gives capture times, hashes, omissions,
redactions, and whether a run was still writing files. The [overview table and plots](../results/public1k-debug-2026-12-03/overview/README.md) summarize this evidence. A captured running run is
not a completed experiment. Large JSON/JSONL evidence may be gzip-compressed.

## Experiment

We compare two selective OT adapters (preservation weights 0.01 and 0.005) with
Diffusion DPO, using the same 1,000 training prompts and cached public SDXL-family
image banks. Each run targets 250 updates, with four prompt groups per update
and shuffled-epoch sampling. This is one pass through the training prompts.

Shared settings are SD1.5, 256 x 256 images, FP32 with strict numerical settings,
LoRA rank 8, learning rate 1e-5, and gradient clipping at 1. Evaluation uses the
same 200 development prompts, four matched original/adapted samples per prompt,
10 DDIM steps, and guidance 7.5. OT differentiates all ten generation steps;
DPO instead trains a denoising preference objective at sampled noise timesteps.

For OT, each prompt has 64 geometry anchors. Up to 32 are cached SDXL-family
images; original SD1.5 images fill the remaining slots. The two sources each
receive half of the anchor weight even when their image counts differ. The
rank-64 global subspace is fitted on training anchors only, then frozen with
the conditional matrices. The 64,000 training gradients retain 82.85% of their
energy in that subspace; development retention is 78.69%.

Each OT problem uses all available teacher images for its prompt and the same
number of freshly generated student images. DPO uses PickScore labels, beta
5000, and deterministic pairs covering the same teacher images. An odd image
count repeats one image. Matching prompt exposure and teacher-image coverage
does not equalize computation, image appearances, or gradient evaluations.

## Results and interpretation

The completed preservation-0.01 run has mean development PickScore gain
**0.0124499655**, with 95% interval **[-0.0011569824, 0.0258129993]**. Its automatic
win fraction is **0.5125**, with interval **[0.48, 0.54375]**. These estimates do
not resolve a reward improvement over the original model.

Transport improvement is **0.0012165868**, with interval
**[0.0003852957, 0.0020539493]**. The matching objective improved on development
prompts without a clearly resolved PickScore gain. This does not establish
that clipping caused the weak reward result. PickScore supplies both training
geometry/labels and the principal evaluator; it is not an independent quality
assessment. Intervals use prompt bootstrap and are conditional on one trained
adapter, not multiple training seeds.

The DPO optimizer completed 250 updates; its final matched evaluation is still
pending in this snapshot. The preservation-0.005 run was still training when
collection started. Inspect each captured status and the derived summary for
its precise recorded update count. Do not compare a training-batch reward or
DPO implicit accuracy with the completed development evaluation.

## What to investigate

1. **Clipping:** all 250 recorded updates in the completed OT and DPO runs
   exceeded threshold 1. Production gradients are averaged over four prompts,
   then clipped once before AdamW. These are pre-clipping norms. Adam's moment
   normalization means raw gradient scaling is not the same as scaling the
   parameter update. Objective scales also differ between OT and DPO.
2. **Preservation versus matching:** scalar loss ratios cannot establish
   parameter-gradient balance. Measure component gradients and their dot
   products with the actual optimizer displacement.
3. **Surrogate alignment:** the fixed quadratic OT metric is reward-sensitive
   but does not directly maximize reward. Use the per-prompt evaluation's
   `local_metric_reward_check` records to inspect where metric and reward
   changes disagree; report the pair types and frozen-anchor limitations.
4. **Preservation and diversity:** outside-subspace drift is a feature-space
   proxy, not a direct measurement of visual style. Inspect diversity and
   matched image examples as well as reward.

The [clipping diagnostic](CLIPPING_DIAGNOSTIC.md) compares independent AdamW
updates from the same saved adapter, optimizer state, raw gradient, and batch.
It writes to a separate output and does not change the production runs. A
one-step diagnostic can identify local effects; it cannot select a superior
end-to-end clipping policy by itself.

## Checkpoints and charting

The current run schedule saves benchmark update 10, regular update 200, and
final update 250. These are sparse, unevenly spaced snapshots. The intervening
model weights cannot be reconstructed from scalar logs. Plot the actual
optimizer-update coordinates; do not imply uniformly sampled checkpoints.
Step-10 benchmark evaluations and the completed OT final evaluation are
included where captured. Other checkpoint evaluations remain pending.

Training metrics are logged every optimizer update. Final evaluation metrics
are summary values; they are not yet a complete checkpoint history on Forge.
The updated exporter explicitly commits each history row, fixing the one-update
display lag caused by buffering the newest explicit-step row. This source change
has not been applied to the already-running uploader. It does not alter model
training or the source metrics.

## Files and source provenance

Start with each run's `train-config.json`, `train.jsonl`, `status.json`,
`geometry-report.json`, and available `evaluation-report.json`/`evaluation.jsonl`.
The input bank and DPO preference manifests identify the data used. Checkpoint
metadata and integrity hashes are included; weights, optimizer tensors, image
banks, and credentials are excluded. The full private originals remain on the
cluster. Redacted paths and identity fields are placeholders, not runnable
connection instructions; numerical experiment measurements are preserved.

The repository includes the code used for the public-data experiment plus
isolated handoff/diagnostic utilities and their tests. Recorded private source
hashes identify the exact files used for existing runs; new utilities do not
retroactively become part of those runs' provenance. Local CPU-only checks,
cluster validation, and any pending GPU diagnostics are documented with the
bundle rather than claiming tests that have not run.
