# Smaller matched experiments from the cached public bank

## Current 1,000-prompt experiment

The current profile uses **1,000 training prompts plus 200 development
prompts**, with **four prompt groups per optimizer update** for both OT arms
and Diffusion DPO. The two preservation weights remain 0.01 and 0.005. All
three use the same teacher images, 256×256 resolution, strict FP32, learning
rate 1e-5 and clipping threshold 1. Geometry still uses 64 anchors per prompt
and 50/50 SDXL/original-SD1.5 source weighting.

After the current 1k/500 geometry writer stops, retain its same 1,000 training
rows and the first 200 development rows in the verified prompt order. Compatible saved
training anchors are reused. The new source must finish its missing anchors
and refit geometry before training. No old adapter or fitted global geometry
is carried into this smaller experiment.

After transferring the updated code, use these settings in the cluster terminal:

```bash
export PICK_ACCOUNT=YOUR_GROUP PICK_PARTITION=YOUR_PARTITION
export PICK_PUBLIC_TRAIN_PROMPTS=1000
export PICK_PUBLIC_EVAL_PROMPTS=200
export PICK_BENCHMARK_UPDATES=10
export PICK_PUBLIC5K_TEACHER_POLICY=student_resolution
export PICK_PUBLIC5K_MIN_TEACHER_IMAGES=14
export PICK_PUBLIC5K_GPU_TYPE=h200nvl
unset PICK_PUBLIC5K_INPUTS PICK_PUBLIC5K_CONFIG PICK_PUBLIC5K_MATERIALIZED
unset PICK_PUBLIC_IMAGES PICK_PUBLIC5K_TRAINING PICK_PUBLIC5K_EVALUATIONS
unset PICK_PUBLIC5K_DPO PICK_PUBLIC5K_DPO_EVALUATIONS

bash cluster/public2k64_reduce.sh
```

The legacy reduction filename supports both 1,000 and 2,000 prompts. With the
explicit setting above, it writes `output/public1k64-inputs-256-min14-dev200-fp32`
from the separate `output/public1k64-inputs-256-min14-fp32` source,
and submits only CPU preparation and dependent GPU geometry. It never submits
training. Once the source says `ready_for_training`:

```bash
bash cluster/public5k64_comparison.sh benchmark
# After all three 10-update runs and their checkpoint-10 evaluations finish:
bash cluster/public5k64_comparison.sh timing > output/public1k64-dev200-runtime.json
```

Each 10-update benchmark visits 40 prompt groups. The shared benchmark
boundary controls both OT/DPO training caps and checkpoint evaluation; an old
checkpoint-20 evaluation cannot satisfy the checkpoint-10 timing gate. It remains resumable after
the timing decision. A full pass is **250 updates**, retaining checkpoints at
10, 200 and 250. Full training is a separate action:

```bash
bash cluster/public5k64_comparison.sh train1000
# After all three full runs finish:
bash cluster/public5k64_comparison.sh evaluate
# After all three evaluations finish:
bash cluster/public5k64_comparison.sh plot
```

All new outputs use `public1k64-*-256-min14-dev200*`; do not point a 1,000-prompt run at old
`public2k64-*`, `public5k64-*`, or previous 1k/500 outputs. Retained
prompt IDs and seeds stay unchanged, allowing completed anchors to be reused;
the smaller development set is chosen without consulting reward scores. The DPO pair count covers all accepted
teacher images for these 1,000 prompts; it is not limited to 1,000 pairs.
The timing report derives throughput from the four-prompt updates and budgets
the same 200 × 4 development evaluation for all three methods.

## Alternative 2,000-prompt profile

The selected experiment has **2,000 training prompts plus the same 500
development prompts**. Each prompt retains all its accepted SDXL teacher
images, with 14–32 images per prompt. The current prepared manifest is sorted
training-first by SHA256 of the normalized prompt. Select its first 2,000
training rows, independently of scores and cache completion. This also keeps
their existing row IDs and generation seeds, making their anchors reusable.

Stopping the old job at 2,000 completed prompts does not complete geometry.
Afterwards the reduced job generates the 500 development anchor banks and
fits new H, U and H_c using only the reduced training set for the global fit.
It retains the 64-anchor, 50/50 source-weighting protocol. No completed 5k
geometry or training adapter is imported into the smaller experiment.

At the observed 15.35 seconds per prompt, starting from the logged 88/5,500
would take roughly 8.2 more hours to reach 2,000 and roughly 2.1 hours for
500 development prompts. These projections exclude queueing, teacher-feature
recomputation, subset validation and geometry fitting. Actual current progress
and prompt image counts can change the estimate.

## Watch the current job until the training-anchor counter reaches 2,000

Transfer only the new `cluster/stop_geometry_at.py` file while the existing
geometry process runs. Do not replace its imported modules or batch scripts
during execution. The full update archive can be uploaded now as a file, but
extract it only after the old geometry job has stopped.

In the cluster repository, replace the placeholders with the active geometry
job's numeric ID and your Slurm account/partition:

```bash
sbatch --account=YOUR_GROUP --partition=YOUR_PARTITION \
  --job-name=stop-geometry-2000 --cpus-per-task=1 --mem=256M \
  --time=2-00:00:00 --output=logs/stop-geometry-2000-%j.out \
  --wrap='python3 -u cluster/stop_geometry_at.py --job-id GEOMETRY_JOB_ID'
```

This separate CPU job polls every 30 seconds and survives disconnecting SSH.
It validates the exact target ID, owner, job name, working directory, command
and log path before requesting cancellation. It only accepts complete progress
lines from a 5,500-prompt geometry run. The geometry code prints those lines
after atomically saving and checking each prompt cache. A few extra prompts may
finish before cancellation, but the smaller experiment still selects exactly
2,000 training prompts. Existing source data/caches remain intact.

The watcher exits if the target finishes first; controller errors fail without
cancelling anything. Check its log if needed. A queued watcher has not started
monitoring yet. This script does not schedule notifications or submit training.

If monitoring manually instead, cancel only the original geometry job once its
`completed_prompts` counter is at least 2,000. Wait for it to leave `squeue`
(including its completing state) before proceeding. The job's accounting state
will be CANCELLED by design; cached completed prompts remain valid.

## Prepare the reduced source and finish its geometry

After the original geometry job stops, extract `public2k64-tools.tar.gz` in the
cluster repository. This source-only archive contains no datasets or weights.
Use the following settings in the cluster terminal:

```bash
tar -xzf public2k64-tools.tar.gz
export PICK_ACCOUNT=YOUR_GROUP PICK_PARTITION=YOUR_PARTITION
export PICK_PUBLIC_TRAIN_PROMPTS=2000
export PICK_PUBLIC_EVAL_PROMPTS=500
export PICK_BENCHMARK_UPDATES=20
export PICK_PUBLIC5K_TEACHER_POLICY=student_resolution
export PICK_PUBLIC5K_MIN_TEACHER_IMAGES=14
export PICK_PUBLIC5K_GPU_TYPE=h200nvl

# Clear manually set old path overrides when switching profiles.
unset PICK_PUBLIC5K_INPUTS PICK_PUBLIC5K_CONFIG PICK_PUBLIC5K_MATERIALIZED
unset PICK_PUBLIC_IMAGES PICK_PUBLIC5K_TRAINING PICK_PUBLIC5K_EVALUATIONS
unset PICK_PUBLIC5K_DPO PICK_PUBLIC5K_DPO_EVALUATIONS

bash cluster/public2k64_reduce.sh
```

The reduction launcher refuses an active old `public5k64-geometry` job. It
submits one CPU subset-preparation job and one dependent GPU geometry job.
It reads `output/public5k64-inputs-256-min14-fp32` and writes the separate
`output/public2k64-inputs-256-min14-fp32` directory. The CPU helper verifies
and hardlinks selected existing image files on the same filesystem, preserves
model cache references, and transfers checked compact training anchors with
an explicit provenance receipt. It does not download or copy large image banks.
The old source is unchanged. A failed preparation is preserved and must be
diagnosed before choosing a fresh destination; existing outputs are not replaced.

The new geometry job reprocesses the selected teacher features, reuses compatible
training anchors, and generates the remaining anchors. It rebuilds all fitted
geometry. Development prompt texts/images remain identical, but their contiguous
IDs and resulting generation seeds change with the smaller dataset; all three
new methods use the same new IDs/seeds and must be evaluated together.

Inspect the smaller source using the same exported settings:

```bash
bash cluster/public5k64.sh inspect
```

Expected subset receipt: 2,000 train, 500 heldout; up to 2,000 reused training
anchor banks. If stopped earlier, missing banks simply generate in the new job.
Wait for `ready_for_training` before benchmarks.

## Benchmark, train and compare all three methods

The existing launcher filenames remain `public5k64_*`; the explicit
`PICK_PUBLIC_TRAIN_PROMPTS=2000` selects the new `public2k64-*` output names.
Both OT runs and DPO use 256×256, strict FP32, learning rate 1e-5, clipping 1,
and eight prompt groups per update. OT uses preservation 0.01 and 0.005.
DPO uses PickScore labels, beta 5000, and within-prompt pairs covering the same
unique teacher image bank. Pair counts are reported from actual selected data;
2,000 prompts does not mean 2,000 preference pairs.

```bash
bash cluster/public5k64_comparison.sh benchmark
# After all three benchmarks and their checkpoint-20 evaluations finish:
bash cluster/public5k64_comparison.sh timing > output/public2k64-runtime.json
```

After reviewing the measured runtime, resume all three to 250 total updates:

```bash
bash cluster/public5k64_comparison.sh train2000
# After all three full runs finish:
bash cluster/public5k64_comparison.sh evaluate
# After their checkpoint evaluations finish:
bash cluster/public5k64_comparison.sh plot
```

Keep the benchmark checkpoint at 20 and production checkpoints at 200 and 250.
Evaluations use 500 development prompts × four samples with shared settings.
Plots go to `output/public2k64-comparison-256-min14/`; y is PickScore gain and
x is squared feature drift from paired original SD1.5 outputs. Feature drift
is an output-preservation proxy, not a direct style measurement. The companion
plot measures drift outside the learned reward subspace. See
[the full timing/plot protocol](THREE_ARM_TIMING_AND_PLOTS.md) for the metrics
and uncertainty definitions; this document supersedes its 5k-specific budget.

The existing W&B follower watches the old 5k output names. Stop that specific
exporter when retiring the 5k runs and submit a follower for the new three paths:

```bash
sbatch --account="$PICK_ACCOUNT" --partition="$PICK_PARTITION" \
  cluster/wandb_metrics.sbatch \
  output/public2k64-pres1e-2-256-min14-fp32 \
  output/public2k64-pres5e-3-256-min14-fp32 \
  output/public2k64-dpo-cover-beta5000-lr1e-5-256-min14-fp32
```

Keep the existing W&B destination environment variable and credentials. The
follower may finish at `benchmark_complete`; restart it with the same paths
and receipts for full training. Exporter completion is separate from training.
