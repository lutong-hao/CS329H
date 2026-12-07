# 5,000 prompts with 64 geometry anchors and larger OT batches

This experiment tests whether richer per-prompt geometry and larger empirical
image distributions improve matching. It is a new data/protocol version;
the existing 10k two-image inputs and runs remain separate.

## Prepared data plan

`output/public5k64-bank/plan-report.json` records a metadata-only scan of all
959,040 comparison rows in the pinned Pick-a-Pic mirror, revision
`f602d48e244a68f04e9bcb6ca2a9ed5bcb578576`. Rows are comparisons, not unique
prompts. The plan excludes image IDs shared across normalized prompts or
associated with inconsistent generator labels.

Only 3,250 eligible prompts have at least 32 SDXL-family images after those
checks. We select the richest 5,500 prompts, capped at 32 images each, with
seeded tie-breaking and an independently shuffled train/development split.
The default minimum after decoding is 16 unique images. The current metadata
selection is richer than that minimum:

| Planned quantity | Training | Development |
|---|---:|---:|
| Prompts | 5,000 | 500 |
| SDXL images | 148,993 | 14,855 |
| Images per prompt, before decoding | 23–32 | 23–32 |
| Mean SDXL images per prompt | 29.7986 | 29.71 |
| Frozen original SD1.5 geometry images to generate | 171,007 | 17,145 |
| Total geometry anchors | 320,000 | 32,000 |

These are planned counts, not completed downloads. Materialization removes
within-prompt decoded-pixel duplicates and excludes all cross-prompt pixel
collisions. Missing or corrupt images reduce a prompt's bank; fewer than 16
valid images causes a clear failure instead of silently dropping prompts.
The actual decoded counts are recorded in `materialization-report.json`.
SD1.5 fills the resulting geometry shortfall up to 64 anchors.

The teacher images include SDXL beta versions. This is a frequent-prompt
subset of public SDXL-family data, not a representative sample of all prompts
or an SDXL 1.0 replication. Selection does not use reward scores. Human ties
and unlabeled comparisons can supply images; OT does not invent preference
labels for these multi-image banks. Original comparison relationships remain
in `data/original-pairs.jsonl` for a separately specified DPO comparison.

## Geometry and matching are separate banks

For a prompt with `m` valid SDXL images, use:

| Purpose | SDXL images | SD1.5 images | Source of SD1.5 images |
|---|---:|---:|---|
| Geometry | m | 64 − m | Frozen original model, generated once |
| Training OT problem | m | m | Current adapted model, fresh seeds each visit |
| Development evaluation | m targets | 4 generated samples | Original and adapted model, paired fixed seeds |

For example, `m=24` gives 24 SDXL + 40 original SD1.5 geometry anchors, but
24 SDXL targets versus 24 adapted SD1.5 samples for OT. The extra original
images never become teacher targets. The SDXL geometry anchors and OT targets
can overlap: they are a fixed training bank used for two related purposes.
Original geometry images are separate from fresh training draws.

Let `g_i` be the scalar PickScore gradient with respect to its image feature.
The agreed **50/50 source weighting** is:

```text
A_c = (0.5 / m) sum_SDXL g_i g_iᵀ
    + (0.5 / (64 − m)) sum_original_SD1.5 g_i g_iᵀ
H   = mean A_c over the 5,000 training prompts
U   = top 64 eigenvectors of H
H_c = Uᵀ A_c U
```

Every prompt has equal total weight. More original images improve the estimate
of their source mean; they do not give that source more than half the weight.
`H`, `U`, and every local `H_c` are frozen during training. Development prompts
do not fit `H` or `U`; their own anchors define their evaluation metric using
the fixed training-fitted `U`.

64 anchors do **not** guarantee local rank 64 or improved reward. Similar
reward gradients can still produce nearly rank-one local metrics. Larger OT
batches reduce the two-image sampling problem but do not remove every bias
or guarantee higher PickScore. Inspect local geometry, reward separation,
diversity, drift, and held-out reward together.

## Fixed training protocol

The default preset is `distillation/configs/public5k64-inputs-256-fp32.json`.

The common-resolution profile first resizes every public SDXL image along its
shortest edge using bilinear antialiasing, then center crops to **256 × 256**.
OT teacher features, geometry gradients and cached PickScore labels are computed
from these pixels. Diffusion DPO uses the identical shared pixel loader before
its VAE. PickScore subsequently applies its usual encoder preprocessing in both
methods. Original SD1.5 anchors and generated/evaluated students are also 256px.
The public JPEG files remain unchanged.

This changes teacher scores and geometry compared with the former native-image
feature path, so it requires **fresh geometry** in
`output/public5k64-inputs-256-fp32`. The already downloaded public image bank and
metadata plan are reused; the scripts verify cached files instead of requesting
another copy. Protocol version 5 prevents silently using the old geometry.

- Two runs: preservation weight **0.01** (`pres1e-2`) and **0.005**
  (`pres5e-3`). The default variant is `pres1e-2`.
- Same data, geometry, fresh adapter initialization seed and prompt order.
- **625 updates × 8 prompts = one shuffled epoch** over all 5,000 prompts.
- Each prompt contributes one equally weighted complete `m`-versus-`m` OT
  loss. Accumulating eight prompts does not combine unrelated prompts into OT.
- Student generation: **256 × 256, DDIM 10, CFG 7.5**, gradients through all
  10 steps; strict FP32 with TF32 disabled and activation checkpointing.
- Learning rate **1e-5**, gradient clipping **1**, LoRA rank **8**, global
  feature rank **64**, OT epsilon **0.05**.
- Preserve the raw preservation definition and its weight. There is no silent
  dimension normalization or arbitrary gradient rescaling.
- Evaluate the complete feature-space OT derivative, then replay one generated
  image at a time for backward. Parameters change only after all eight prompt
  gradients have accumulated. VRAM does not need to hold 32 denoising graphs.
- Save adapter, optimizer, scaler, random state and sampling state at updates
  **200, 400, 600 and final 625**. The benchmark additionally saves update 20.

One epoch is an initial compute budget, not a claim of convergence. Clipping
remains at 1 because the diagnostics did not establish a universally better
threshold. Monitor actual progress and update norms; frequent clipping alone
does not establish numerical failure. `student_variant=fp16` selects the same
stored base weights as prior runs; the precision policy casts execution to
FP32.

## Approved minimum-14 recovery

The completed image download failed finalization because four training
prompts retained only 14 or 15 valid images after duplicate removal. This was
not successful geometry preparation. The approved recovery keeps all 5,000
training and 500 development prompts and explicitly lowers the accepted
minimum to **14**. The default minimum-16 profile remains available.

Recovery verifies the completed shard receipts, image byte hashes and decoded
pixels locally, then applies the same duplicate filtering. It preserves the
original minimum-16 metadata plan, receipts and image files. It does not
download or copy image payloads. Local validation can still take substantial
CPU and storage time. The new manifest and provenance are written under
`output/public5k64-bank/finalized-min14`; manifest image paths continue to refer
to the original bank's `data` directory.

The 64-anchor and 50/50 source-weighting rules do not change. For example, a
14-image prompt uses 14 SDXL and 50 original SD1.5 geometry anchors, while its
OT problem uses 14 teacher and 14 current-student images. DPO covers those
same 14 valid SDXL images. All other numerical settings remain unchanged.

After transferring the updated code, use the authenticated cluster terminal
with your account and partition already exported:

```bash
export PICK_PUBLIC5K_TEACHER_POLICY=student_resolution
export PICK_PUBLIC5K_MIN_TEACHER_IMAGES=14
export PICK_PUBLIC5K_GPU_TYPE=h200nvl
bash cluster/public5k64.sh prepare
```

This submits CPU cached-image validation and model preparation, then dependent
GPU geometry. The H200 type must be advertised by the cluster; it is requested
only for GPU jobs. No training is submitted yet. Clear manually exported input,
config, training, evaluation or materialization output overrides before
switching profiles. Keep the minimum and GPU selections set for subsequent
commands.

Inspect with `bash cluster/public5k64.sh inspect`. Wait for recovery
materialization status `complete`, input status `ready_for_training`, and
`output/public5k64-inputs-256-min14-fp32/geometry.complete`. Then submit all
three 20-update benchmarks:

```bash
bash cluster/public5k64.sh benchmark pres1e-2
bash cluster/public5k64.sh benchmark pres5e-3
bash cluster/public5k64_dpo.sh benchmark
```

After each finishes, inspect its results and estimate the remaining training:

```bash
bash cluster/public5k64.sh inspect pres1e-2
bash cluster/public5k64.sh inspect pres5e-3
bash cluster/public5k64_dpo.sh inspect
.venv/bin/python cluster/estimate_public5k_runtime.py
```

The runtime helper defaults to the three `-256-min14` runs. It reports each
run's arithmetic mean and median update time, excludes initial warmup updates
when enough measurements remain, and estimates from the **saved checkpoint**.
After a saved update-20 benchmark, **605 updates remain** to reach 625 total:

```text
remaining training hours = (625 − saved_checkpoint_step) × mean_update_seconds / 3600
```

The report also sums remaining GPU-hours and shows an ideal parallel elapsed
time when all three configurations and data hashes match. Parallel timing
assumes one GPU per run with the measured throughput. Estimates exclude data
and geometry preparation, model loading/conditioning, checkpoint I/O,
evaluation and queueing. Confirm the GPU actually allocated in each job log;
an H200 request or copied environment metadata does not establish H200 timing.

Use `train pres1e-2`, `train pres5e-3` and `public5k64_dpo.sh train` only after
checking the benchmarks and budgets. The recovery profile uses separate
`-min14` input, training and evaluation directories; unchanged minimum-16
commands below describe the default names. DPO details are in
[the matched comparison guide](PUBLIC_5K_DPO_COMPARISON.md).

## Storage and runtime

The local plan occupies about **70 MiB** and contains metadata only. Download
images and generate anchors on the cluster. The image loader reads selected
Parquet columns, but column chunk sizes can require nearly the whole training
split: the plan touches 645 shards totaling **321.7 GB (299.6 GiB)** before
retries. This is potential network transfer, not retained disk usage. The
default transfer ceiling is **400 GiB**, persisted across retries.

Only selected source image bytes are retained. Original SD1.5 anchor caches
contain features, scores, gradients, seeds and tensor hashes, not RGB tensors.
Training variants share verified immutable images and tensor banks through
hardlinks on the same filesystem; cross-filesystem copies are a fallback.
Do not edit these linked inputs in place. Checkpoints stay on the cluster.

Geometry alone requires roughly 188,000 original SD1.5 generations across
training and development. Each training epoch generates about 149,000 adapted
images, their original same-noise references, and differentiable replay passes.
This can be a multi-day GPU workload. The old two-image pilot is not a reliable
walltime estimate for strict-FP32, full-trajectory, large-batch training.

Run 20 updates first. The inspector reports recent median seconds/update;
the minimum-14 runtime helper above uses the recent arithmetic mean to project
total compute:

```text
remaining training hours ≈ (625 − saved_step) × mean_seconds_per_update / 3600
```

Geometry, checkpoint I/O, evaluation and queueing are additional. The benchmark
contains variable-sized banks, so allow runtime margin. The default job limits
(2 days CPU preparation, 3 days geometry, 12 hours benchmark, 7 days training)
are allocation limits, not measured estimates. Override `PICK_DATA_WALLTIME`,
`PICK_GEOMETRY_WALLTIME`, `PICK_BENCHMARK_WALLTIME`, `PICK_TRAIN_WALLTIME`, or
`PICK_EVAL_WALLTIME` after measuring. A timeout resumes from the last complete
checkpoint; updates since that checkpoint are repeated.

## Transfer from your computer

Use a local terminal for these commands. Finish jobs that read the existing
source tree before replacing code, or transfer to a separate checkout.
Replace `TRANSFER_HOST` and `REMOTE_REPO` with your own connection and path:

```bash
cd /path/to/local/teammate-code
export TRANSFER_HOST='user@transfer-host'
export REMOTE_REPO='/path/to/cluster/repository'

rsync -av --exclude '.git/' --exclude '.venv/' --exclude '__pycache__/' \
  --exclude 'output/' --exclude 'data/' --exclude 'cache/' --exclude 'logs/' \
  ./ "$TRANSFER_HOST:$REMOTE_REPO/"

ssh "$TRANSFER_HOST" "mkdir -p '$REMOTE_REPO/output/public5k64-bank'"
rsync -av output/public5k64-bank/ \
  "$TRANSFER_HOST:$REMOTE_REPO/output/public5k64-bank/"
```

The second transfer is necessary because the first excludes `output/`.
The plan is self-contained; its original temporary metadata cache is not needed
by the cluster. No model/checkpoint download to the laptop is required.

## Launch from the authenticated cluster terminal

Use the existing prepared `.venv`. The materializer needs `pyarrow`, `requests`
and Pillow, already dependencies of the dataset environment. Set your account
and partition explicitly; these scripts contain no personal cluster ID.

```bash
cd /path/to/cluster/repository
export PICK_ACCOUNT='your-group'
export PICK_PARTITION='your-partition'
export PICK_PUBLIC5K_TEACHER_POLICY=student_resolution

bash cluster/public5k64.sh prepare
```

This queues CPU materialization/model preparation, followed by GPU geometry
with `afterok`. It does not submit training. The range-based materializer uses
`pre_buffer=False` and disables threaded Parquet reads; it does not use the
early-stopped streaming iterator that previously crashed during shutdown.
There is no promise that a different environment cannot expose another error.

Inspect both the job log and saved state:

```bash
squeue -u "$USER"
bash cluster/public5k64.sh inspect
tail -n 60 logs/public5k64-data-JOBID.out
tail -n 60 logs/public5k64-geometry-JOBID.out
```

Require materialization `complete`, input status `ready_for_training`, and
`output/public5k64-inputs-256-fp32/geometry.complete`. Check the actual count
histogram and `anchor_weighting`. If data succeeded and geometry failed,
rerun only geometry with `bash cluster/public5k64.sh geometry`.

To select a particular GPU model, set the type exactly as advertised by
`sinfo -o '%N %G'` before submitting. For example, on a cluster advertising
`gpu:h200nvl`, use:

```bash
export PICK_PUBLIC5K_GPU_TYPE=h200nvl
```

Both `public5k64.sh` and `public5k64_dpo.sh` then request one GPU with
`--gres=gpu:h200nvl:1` for geometry, benchmarks, training and evaluation. CPU
data and variant preparation remain CPU jobs. Without this variable, GPU jobs
request `gpu:1`. This setting affects new submissions only; existing queued or
running jobs are unchanged. Use the same GPU type for the timing benchmark and
full run, and inspect the submitted job's GRES request. A typed request can wait
for that GPU even when other GPU models are available. Do not use a global
`SBATCH_GRES` override with these mixed CPU/GPU launchers.

Submit the benchmarks:

```bash
bash cluster/public5k64.sh benchmark pres1e-2
bash cluster/public5k64.sh benchmark pres5e-3
```

Each submission first creates an input-verified variant and then runs through
update 20. Inspect after the jobs finish:

```bash
bash cluster/public5k64.sh inspect pres1e-2
bash cluster/public5k64.sh inspect pres5e-3
```

Require 20 successful updates and a verified resumable checkpoint, finite
losses, and plausible OT/reward/diversity/drift. Compare the saved initial
adapter hashes if diagnosing differences between arms. If the benchmark
reveals unstable behavior, retain it for diagnosis before spending the full
budget. To continue with exactly the saved optimizer and random state:

```bash
bash cluster/public5k64.sh train pres1e-2
bash cluster/public5k64.sh train pres5e-3
```

These resume to **625 total updates**, not 625 additional updates, and perform
final evaluation. Repeating `train` resumes a failed run. Do not submit two
writers for the same output concurrently.

The two training outputs are `output/public5k64-pres1e-2-256-fp32` and
`output/public5k64-pres5e-3-256-fp32`. Explicit `matching` and `pres1e-3`
commands still select weights 0 and 0.001 respectively. All variants use the
same frozen input geometry, whose preparation does not depend on preservation
weight.

To continue a historical native-teacher run, explicitly select the native
profile, for example:

```bash
PICK_PUBLIC5K_TEACHER_POLICY=native bash cluster/public5k64.sh inspect matching
```

That profile uses the original `public5k64-inputs-fp32` configuration and
directories without `-256`. Its teacher feature preprocessing differs from
DPO's 256px VAE inputs, so it is not the new common-teacher-resolution comparison.
When switching profiles, clear any manually exported `PICK_PUBLIC5K_INPUTS`,
`PICK_PUBLIC5K_CONFIG`, `PICK_PUBLIC5K_TRAINING` and `PICK_PUBLIC5K_EVALUATIONS`
overrides first. Neither profile changes existing files in the other.

## Evaluate the saved trajectory

After training, submit the shared matched evaluator:

```bash
bash cluster/public5k64.sh evaluate pres1e-2
bash cluster/public5k64.sh evaluate pres5e-3
```

This evaluates updates 200, 400, 600 and 625 with identical 500 development
prompts, four generation seeds per prompt, resolution, sampler and scorer.
It verifies data/geometry/checkpoint hashes. Completed evaluations are reused
only with matching receipts; interrupted attempts are preserved and retried.
Results are in:

```text
output/public5k64-pres1e-2-256-checkpoints/trajectory.json
output/public5k64-pres5e-3-256-checkpoints/trajectory.json
```

The four-sample evaluation is paired across methods/checkpoints but its OT
statistic has a different empirical batch size from training's `m` samples.
Do not interpret their raw OT values as the same objective. PickScore gain,
win fraction, feature diversity and preservation drift remain useful matched
development comparisons. PickScore supplies both geometry and the principal
reward evaluator; this is not independent human preference evidence.

These development prompts may overlap earlier public-data experiments or
PickScore pretraining. They are not an untouched final test. Selecting a
checkpoint or preservation weight on them requires a separate final test for
a final claim. Larger anchors/batches, the different prompt population and
full-trajectory gradients change several variables from the old pilot;
comparisons to it are exploratory. A causal sample-count ablation should use
the same selected prompts with smaller subsets. A fair DPO comparison must
also use this new prompt split and matched evaluation; the previous 10k DPO
run is not directly comparable to this experiment.

## Recreate the metadata plan

For the entire acquisition pipeline from a clean checkout, follow the [public-data training recipe](../../../README.md#train-the-512px-image-model-from-scratch-on-one-gpu). With the pinned shard index and projected metadata cache produced in step 2, the individual planning command is:

```bash
python -m distillation.public_banks plan \
  --output output/public5k64-bank \
  --metadata-cache /path/to/metadata-cache \
  --source-index /path/to/source-index.json \
  --train-prompts 5000 --eval-prompts 500 \
  --min-teacher-images 16 --max-teacher-images 32 --seed 329
```

The plan can exclude prior prompt manifests with repeated `--exclude-manifest`
arguments, or reserve `--test-prompts` separately, but those are changed
selections and require a fresh output directory. Image downloading happens
only under the separate `materialize` command used by the CPU batch job.
