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

The [completed DPO inspection package](../results/dpo-final-2026-12-03/README.md)
contains the final checkpoint-250 DPO evaluation and a new evaluation of the same
OT-0.01 checkpoint on matching A6000 hardware. All 800 original-model scores,
prompt IDs and sample seeds agree exactly between these two evaluations.

| Final adapter | Mean PickScore gain | 95% prompt-bootstrap interval | Outside-subspace feature drift |
|---|---:|---|---:|
| Diffusion DPO | 0.0138199 | [0.0011883, 0.0258840] | 8.78397 |
| Selective OT, preservation 0.01 | 0.0125414 | [-0.0010466, 0.0257848] | 9.98651 |

The paired DPO-minus-OT reward difference is **0.00127845**, with interval
**[-0.01260319, 0.01486596]**. This comparison does not resolve which method has
higher reward. Both automatic win fractions are 0.51375. The exploratory paired
outside-drift difference is -1.20255, with interval [-1.84921, -0.58240]; this is
feature-space drift, not a direct measure of visual style.

The earlier H200 OT evaluation remains unchanged in the historical bundle.
Comparing DPO on A6000 against that older evaluation failed the original-score
agreement check; the matching-hardware OT evaluation above supplies the valid
comparison. No tolerance was relaxed and no adapter was retrained for this check.

DPO used 29,773 unique SDXL-family images from 1,000 training prompts. Pairing
within each prompt to cover every image, with one repeated image in odd-sized
banks, produced 14,970 pairs. At four prompt groups per update, 250 updates is
one pass through all prompts/pairs, with one posterior/noise/timestep draw per
pair. Equal teacher-image coverage does not establish convergence. The
[learning-signal audit](../results/dpo-final-2026-12-03/README.md) separates weak
online preference learning from what still requires a fixed-bank checkpoint
probe; [probe instructions](DPO_PROBE.md) explain that read-only diagnostic.

The preservation-0.005 run was still training in the historical collection.
Inspect its recorded status before treating it as a completed comparison.
PickScore supplies both training geometry/labels and the principal evaluator;
it is not an independent quality assessment. These are reused development
prompts and one training seed. Intervals condition on a trained adapter and do
not measure variation across training seeds.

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
Step-10 benchmark evaluations, the completed OT final evaluation, and the
completed DPO checkpoint-250 evaluation are included in their linked bundles.
These are not a dense evaluation trajectory across all 250 updates.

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
