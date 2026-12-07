# Three-method timing, checkpoints, and reward–drift comparison

The current reduced experiment is **1,000 training prompts plus 200 development
prompts**, selected with `PICK_PUBLIC_TRAIN_PROMPTS=1000` and
`PICK_PUBLIC_EVAL_PROMPTS=200`. Outputs have a separate `-dev200` suffix. All three methods use
four prompt groups per optimizer update, 10-update timing benchmarks, and a
250-update full budget with checkpoints at 10 (benchmark), 200 and 250.
`PICK_BENCHMARK_UPDATES=10` applies to all three training caps and their matched
evaluations. The 2k/5k profiles retain their 20-update benchmark default; either
10 or 20 can be selected explicitly. Use
[the reduction guide](PUBLIC_2K_REDUCTION.md#current-1000-prompt-experiment)
for its commands and `public1k64-*` output paths. The geometry, matched
resolution, evaluator and reward–drift definitions below are shared across
profiles. The eight-prompt/625-update settings below describe the original
5,000-prompt option only; they do not override the 1,000-prompt preset.

First complete the existing shared data and geometry jobs. Then measure all
three methods before deciding between 2,500 and 5,000 **training** prompts.
Both budget options retain the same 500 development prompts. Nothing in the
benchmark coordinator automatically continues into full training.

## Common comparison protocol

| Setting | OT preservation 0.01 | OT preservation 0.005 | Diffusion DPO |
|---|---|---|---|
| External supervision | Same selected SDXL-family prompt/image banks | Same | Same unique prompt/image banks |
| Image resolution | 256 × 256 | 256 × 256 | 256 × 256 |
| Base / adapter | Pinned original SD1.5, fresh rank-8 UNet LoRA | Same | Same |
| Training precision | Strict FP32 | Strict FP32 | Strict FP32 |
| Learning rate / clipping | 1e-5 / 1 | 1e-5 / 1 | 1e-5 / 1 |
| Prompt groups per update | 8 | 8 | 8 |
| Objective-specific setting | Preservation 0.01 | Preservation 0.005 | Beta 5000, frozen PickScore labels |
| Development evaluation | Same 500 prompts × 4 samples, same noise seeds | Same | Same |
| Evaluation sampler | DDIM, 10 steps, CFG 7.5, 256 × 256 | Same | Same |

For a prompt with `m` cached SDXL images, OT matches `m` fresh student images
to all `m` teachers. DPO makes `ceil(m/2)` preference pairs covering those same
teacher images. An odd image count repeats one image, which is recorded.
The exact DPO pair count is the sum of those per-prompt counts, not the number
of prompts. Each method weights prompts equally. Matched image exposure does
not mean matched computation: DPO's denoising loss and OT's differentiable
generation perform different amounts of work. Beta 5000 is the specified
initial baseline, not a claim that DPO is optimally tuned.

Geometry has 64 anchors per prompt: up to 32 cached SDXL images and enough
frozen original SD1.5 samples to reach 64. Each source contributes half the
geometry weight even when counts differ. The rank-64 global subspace is fitted
only on training prompts. Both OT arms share the same frozen geometry.

## Transfer after the current geometry job has finished

From the local repository, replace the transfer placeholders with your own
cluster connection. Transfer these files together because the updated training
wrappers call the new timing helper. Training images and weights stay on the
cluster. Do not replace the evaluator while an evaluation job is using it.

```bash
rsync -avR \
  cluster/time_command.py \
  cluster/variant.sbatch \
  cluster/dpo_public5k64.sbatch \
  cluster/checkpoint_benchmark.sbatch \
  cluster/plot_comparison.sbatch \
  cluster/public5k64_comparison.sh \
  cluster/estimate_public5k_runtime.py \
  distillation/evaluate_checkpoints.py \
  distillation/plot_trajectories.py \
  docs/THREE_ARM_TIMING_AND_PLOTS.md \
  docs/PUBLIC_5K_DPO_COMPARISON.md \
  USER@TRANSFER_HOST:REMOTE_PROJECT/
```

## Measure before choosing the training budget

In the authenticated cluster terminal, from the repository root:

```bash
export PICK_ACCOUNT=YOUR_GROUP PICK_PARTITION=YOUR_PARTITION
export PICK_PUBLIC_TRAIN_PROMPTS=5000 PICK_BENCHMARK_UPDATES=20
export PICK_PUBLIC_EVAL_PROMPTS=500
export PICK_PUBLIC5K_TEACHER_POLICY=student_resolution
export PICK_PUBLIC5K_MIN_TEACHER_IMAGES=14
export PICK_PUBLIC5K_GPU_TYPE=h200nvl
bash cluster/public5k64.sh inspect
```

Require `ready_for_training` for the shared inputs and `geometry.complete`.
Submit this action once:

```bash
bash cluster/public5k64_comparison.sh benchmark
```

It submits three 20-update GPU benchmarks and three dependent checkpoint-20
evaluations, plus CPU variant creation if needed. Every evaluation uses the
full 500 × 4 development protocol, so evaluation time is measured directly.
Jobs may wait for hardware or dependencies. The coordinator prints each job
ID; it uses separate jobs rather than a job array. It does not submit full
training. If a submission or execution fails, inspect the listed jobs before
resubmitting so that the same run is not trained by concurrent jobs.

Both training methods save a resumable adapter, optimizer, RNG and prompt
sampling state at update 20. If 5,000 prompts are selected, the benchmark's
training work is retained. The GPU model and elapsed execution time are saved
under `output/experiment-timings/`, outside the scientific run directories.
Timing includes model loading, source checks, and checkpoint I/O around the
training command; per-update logs separately measure optimization throughput.
An interrupted timing receipt cannot establish successful completion.

The existing W&B follower treats `benchmark_complete` as a terminal stage.
If it exits after these short runs, restart that follower when full training
continues, using the same run directories and export receipts.

When the benchmarks and their evaluations have completed:

```bash
bash cluster/public5k64_comparison.sh timing > output/three-arm-runtime.json
```

The report compares 313 and 625 updates, uses recent arithmetic-mean update
time after warmup, and includes the measured development-evaluation cost.
When a fresh evaluation's timing receipt is verified, that cost also includes
the surrounding input validation and output sealing. Reused results cannot
provide a fresh runtime measurement; without a valid wrapper receipt, the
report uses the inner evaluator time and identifies the excluded overhead.
It reports each method, total sequential GPU hours, and an ideal parallel
wall-time estimate requiring three available GPUs. Existing OT launchers also
run a final evaluation automatically; that additional evaluation is budgeted
separately from the sealed checkpoint trajectory. The step-20 evaluation is
already-paid benchmark work and is excluded from projected future cost.

One short run cannot determine queue waits, every later checkpoint-write cost,
or throughput for a different image-count distribution. Unknown costs are
reported as unknown, not zero. Use the measured totals and observed setup
overhead to decide the budget; do not call optimization-only time the complete
campaign duration. Existing data collection and geometry are shared sunk costs.

## What the 2,500 option means

The 2,500 estimate is a planning projection, not a launch preset. A true
2,500-prompt experiment needs one seeded, frozen subset shared by all three
methods, retaining each selected prompt's entire teacher bank. Refit the
global and local geometry using only those selected training anchors; cached
anchor gradients and weights can be reused without regenerating images.
Keep the same 500 development prompts. Save a new source identity and fresh
training outputs, and start all three adapters from the original base.

Do not rename a 5,000-prompt run or merely stop it at 313 steps. With fixed
eight-prompt accumulation, 313 steps make 2,504 prompt visits; an exact
2,500-prompt pass needs a final four-prompt update with correct normalization.
The current estimate discloses that approximation. Implement the chosen
subset and update policy before submitting a 2,500-prompt training run. Do not
resume the 5,000-prompt timing checkpoint into a changed dataset.

## If 5,000 training prompts are selected

After reviewing the timing report, continue the three benchmarks:

```bash
bash cluster/public5k64_comparison.sh train5000
```

This resumes to 625 total updates, one shuffled pass over 5,000 training
prompts. Checkpoints are kept at 20, 200, 400, 600 and 625. The checkpoint
directories contain the adapter and exact resume state; retain them on the
cluster until evaluation and diagnosis are complete. Nothing downloads those
weights to the laptop.

After **all three** full training jobs finish, submit matched evaluations:

```bash
bash cluster/public5k64_comparison.sh evaluate
```

The coordinator requires each final checkpoint and finished training status.
It evaluates 200, 400, 600 and 625 for each method in isolated processes,
checks hashes before and after inference, and seals the completed outputs.
The earlier checkpoint-20 timing evaluations live in separate directories.
Repeated evaluation reuses verified completed results and preserves failed
attempts before retrying them.

## Plot the reward–drift trajectories

After all three trajectory evaluations finish:

```bash
bash cluster/public5k64_comparison.sh plot
```

This submits a CPU plotting job. Its default output is
`output/public5k64-comparison-256-min14/`. Set `PICK_COMPARISON_PLOTS` to a new
absolute directory when creating another version of the plots. Existing plot
directories are not overwritten.

The main plot uses:

```text
y = mean PickScore(adapted image) - PickScore(original image)
x = mean squared full PickScore-feature drift / feature dimension
  = (preservation_squared + projected_drift_squared) / 1280
```

Scores are paired by prompt and generation seed. Each mean first averages the
four samples within a prompt, then averages across prompts. The dimension and
orthonormality of U are read from verified geometry rather than assumed.
Original SD1.5 is the origin (0, 0); higher and farther left means more reward
gain with less measured feature movement. Each method has its own color and
checkpoints are connected in update order and labeled by step.

This feature movement is a proxy for preserving the original outputs. It is
not a direct measurement of visual style, and the same PickScore encoder
provides reward and drift features. Pair it with qualitative matched images
and independent quality/style measures before making a style-preservation
claim. The plots make the narrower claim explicit.

Files produced:

- `tradeoff.png` and `tradeoff.pdf`: full feature drift versus PickScore gain.
- `complement-tradeoff.png` and `.pdf`: drift outside the learned reward
  subspace, divided by its dimension, versus gain.
- `progress.png` and `.pdf`: gain, total drift and complementary drift versus
  optimizer updates for all three methods.
- `trajectories.csv` and `report.json`: plotted values, uncertainty and checks.

Error bars are 95% marginal prompt-bootstrap intervals using the same prompt
resamples for both axes, all checkpoints and all methods. They are not joint
confidence regions or variation across training seeds. The tool rejects
incompatible data, geometry, checkpoints, prompts, noise, generation settings,
or original-model scores instead of mixing them into one figure. These are
development trajectories; choosing checkpoints with these results requires
an untouched final test for a final performance claim.

Copy only this small plotting directory to the laptop for sharing; no model
checkpoints are needed to view the PNGs, PDFs or CSV.
