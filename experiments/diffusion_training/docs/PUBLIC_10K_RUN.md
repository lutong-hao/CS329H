# Public 10k run: strict fp32, balanced anchors, preservation 0.005

**Historical provisional preset.** For the next run, use the
[updated data and two-run training workflow](PUBLIC_10K_NEXT.md), which includes
the completed control results, an 8/10-step backward comparison and preservation
weights 0 and 0.001. The commands below retain the earlier 0.005 configuration.

This is a starting configuration for a larger selective-distillation experiment,
not a validated optimum. The earlier 1,000-update pilot had an uncertain
PickScore gain of +0.0283 (95% prompt-bootstrap CI −0.0277 to +0.0858).
More data, balanced anchors, and larger student sets need a new evaluation;
they do not guarantee a gain.

The preset is [public10k-balanced2-fp32.json](../distillation/configs/public10k-balanced2-fp32.json).
Use the `public10k` preparation profile and `geometry10k`, `benchmark10k`, and
`train10k` GPU modes below. The preset alone does not set the dataset counts;
the profile supplies them. It creates a fresh run and does not continue an old
pilot adapter. The older fp16 preset remains available for historical reference.

The latest fixed-input probe found checkpointing/tracing gradients consistent
in strict fp32 and directional finite differences within a few percent at
usable perturbation sizes on the tested case. This supports a small training
benchmark in that execution policy; it does not validate all prompts or the old
fp16 runs. Preparation, geometry, training, and evaluation now share the saved
strict policy. New strict runs require matching geometry policy receipts.

## Parameters

| Setting | Initial value | Reason |
|---|---:|---|
| Training comparisons | 10,000 distinct prompts, two public images each | 20,000 cached teacher images |
| Development comparisons | 500 additional distinct prompts | Excluded from global geometry fitting and optimization |
| Local geometry anchors | 2 teacher + 2 original SD1.5 images per prompt | Balanced teacher/original-student geometry |
| Global subspace rank | 64 | Keep the pilot rank while changing the data and anchors |
| Student / teacher images per OT problem | 4 / 2 | Larger generated sets, using both available public targets |
| Prompt accumulation | 8 | Average eight prompt losses before an optimizer update |
| Successful optimizer updates | 1,250 | One shuffled pass: 1,250 × 8 = 10,000 prompts |
| Learning rate | `1e-5` | Conservative starting point from the pilot |
| Preservation weight | `0.005`, provisional | Applied to the existing raw squared drift outside U; still needs calibration |
| Gradient clipping | `1.0` | Retain while measuring optimization and clipping |
| Sinkhorn epsilon | `0.05` | Keep the pilot transport setting |
| LoRA rank | 8 | Same trainable adapter capacity as the pilot |
| Generation | 256 px, 10 DDIM steps, guidance 7.5 | Shared original/adapted sampling settings |
| Backpropagation | Last 8 denoising steps | Same truncated gradient as the pilot |
| Precision / checkpointing | strict fp32 / enabled | TF32 disabled, math attention, shared numerical policy |
| Evaluation samples | 4 per development prompt | 2,000 matched original/adapted generations each |
| Checkpoint interval | 50 updates | Recoverable progress during a long job |
| Seed | 329 | Recorded, deterministic prompt order and sample seeds |

Each local H_c uses **four image gradients for its own prompt**, not all 10,000
comparisons. Its rank is at most four inside the global 64-dimensional space.
Global H and U use **40,000 training anchor gradients** (10,000 × 4).
The 500 development prompts have separate local metrics and do not fit H or U.
All geometry is frozen during training. Original-student anchors are generated
once during geometry preparation; the two public images remain the teacher
target bank. Adding original anchors does not create extra teacher samples.

The effective update contains eight different prompts and 32 student images.
Each prompt retains its own 4-versus-2 transport problem; accumulation does not
merge prompts into one transport distribution. Replayed backward passes process
images individually, so this is not a 32-image simultaneous GPU batch.

The new `shuffled_epochs` policy visits every training prompt once before
reshuffling. Its position is checked on resume, and failed AMP attempts retry
the same prompt batch. Older configurations retain sampling with replacement.
Inspect this first epoch before extending the budget. Do not change settings in
an existing run directory; use a new run for a different configuration.

Preservation is **not dimension-normalized** in this preset. A weight of 0.005
does not imply a particular gradient ratio: measure component gradients at the
new checkpoint. It is a provisional drift-control setting, not a tuned optimum.
Use the [fixed-input checks](DIAGNOSTIC_PLAN.md) and controlled weight comparisons
to assess matching progress and drift before investing in a long run. Keep
clipping at 1.0 initially; frequent clipping alone does not prove a bad backward
pass, and lowering the learning rate does not directly reduce raw gradients.

The serialized student weight variant remains `fp16`, matching the previously
diagnosed base checkpoint, while model computation uses fp32. Changing the
serialized variant would also change the starting weights. Do not interpret
the variant name as the computation policy.

## Data availability and storage

The source is the pinned [Pick-a-Pic v2 mirror](https://huggingface.co/datasets/liuhuohuo2/pick-a-pic-v2)
used by this repository. Both image generator labels must start with
`stable-diffusion-xl`; these include SDXL-family/beta images, not exclusively
SDXL 1.0. Selection requires binary, non-tie labels, but both images are teacher
targets in this method, including the less-preferred image.
Human labels do not weight the transport loss. Thus this experiment transfers
the public SDXL-family image distribution; it is not preference-weighted
training. Check teacher-versus-original reward separation and label/PickScore
agreement in the geometry report before expecting a reward gain. Winner-only
or winner-weighted targets would be separate method ablations.

Before downloading image payload columns, CPU preparation runs a metadata-only
candidate check for 10,000 training and 500 development prompts. This has not
yet been run against the live dataset for this preset. The scan limit is
1,000,000 source rows. A sufficient candidate count is preliminary: full
selection still rejects corrupt images, shared image IDs, and duplicate decoded
pixels. Preparation fails if it cannot meet both exact quotas; it never silently
uses fewer pairs. The report is `public-preflight.json`.

Only selected images are retained by the data stage, but streaming the source
can transfer much more than the selected images. Network and decoding time are
not estimated from the GPU training speed. The split is a seeded normalized-
prompt hash within the source train split. These are development prompts;
neither exclusion from PickScore pretraining nor an untouched final test is
claimed. Keep a separate final test for the eventual comparison.

Store this run on the cluster. The 21,000 original-student anchor tensors alone
need about **15.4 GiB** at 256 px in float32, before teacher JPEGs, geometry,
features, model caches, and checkpoints. Check available shared-storage capacity
before submission. Checkpoints are small LoRA/optimizer states, not copies of
SD1.5; their exact size depends on the saved state. Download reports and plots
first rather than the whole output directory.

## Runtime and allocation

There is no measured runtime or peak GPU-memory estimate for this strict-fp32
configuration yet. The old 32.8-hour extrapolation came from fp16 timings and
must not be treated as a strict-fp32 estimate. Run **20 successful updates** with
the final configuration first. Estimate remaining training as
`(1250 - completed_updates) × recent_seconds_per_update / 3600` hours, then
allow additional time for evaluation and overhead. Queueing, public-data
transfer, and geometry are separate. Keep the benchmark and full run on the
same GPU type for a useful estimate.

The commands request 24 hours for CPU preparation, 24 hours for geometry, and
4 hours for the training benchmark. These are initial allocation allowances,
not measured completion times. The full-run example requests three days;
adjust this after the benchmark and within your account limits. The run is
checkpointed; if an allocation expires, resubmit with the same settings. An
interrupted geometry stage reuses cached original anchor images while
recomputing features.

The benchmark uses an execution-only absolute update cap of 20 while keeping
the saved training budget at 1,250. It saves checkpoint 20, including optimizer,
RNG state and shuffled-prompt position, and leaves training incomplete. The full
run resumes this state. Do not change the preset to 20 updates and later back
to 1,250: that changes the saved request. Do not use `fork_training.py` to
continue this benchmark, because a fork starts a fresh optimizer and adapter.

## Transfer and submit

First copy the updated source from your **Mac terminal** using step 1 of
[the transfer guide](NEXT_EXPERIMENTS.md#1-transfer-the-code-from-your-mac).
It copies code and configuration without copying large outputs or private files.

Then use your **authenticated cluster Bash terminal**. Enter the repository
where the existing environment/model cache lives. Set private account/partition
values as in [cluster setup](CLUSTER_SETUP.md). The commands require both values
explicitly. The explicit config below avoids
inheriting a pilot config from an earlier shell session.

```bash
cd /path/to/cluster/repository
source cluster/env.sh
export PICK_SOURCE=comparisons
export PICK_CONFIG="$PICK_REPO_ROOT/distillation/configs/public10k-balanced2-fp32.json"
export PICK_RUN_NAME=public10k-balanced2-pres5e-3-fp32
export PICK_BENCHMARK_UPDATES=20

: "${PICK_ACCOUNT:?Set your cluster account}"
: "${PICK_PARTITION:?Set your GPU partition}"
pick_slurm=(--account="$PICK_ACCOUNT" --partition="$PICK_PARTITION")
mkdir -p logs

pick_prepare_id=$(sbatch --parsable "${pick_slurm[@]}" \
  --job-name=pickscore-public10k-data --time=24:00:00 --mem=32G cluster/prepare.sbatch public10k) &&
pick_geometry_id=$(sbatch --parsable "${pick_slurm[@]}" \
  --dependency="afterok:${pick_prepare_id%%;*}" --kill-on-invalid-dep=yes \
  --job-name=pickscore-public10k-geometry --time=24:00:00 --mem=64G cluster/gpu.sbatch geometry10k) &&
pick_benchmark_id=$(sbatch --parsable "${pick_slurm[@]}" \
  --dependency="afterok:${pick_geometry_id%%;*}" --kill-on-invalid-dep=yes \
  --job-name=pickscore-public10k-benchmark --time=04:00:00 --mem=64G cluster/gpu.sbatch benchmark10k) &&
printf 'Prepare: %s\nGeometry: %s\nBenchmark: %s\n' \
  "$pick_prepare_id" "$pick_geometry_id" "$pick_benchmark_id"
```

The CPU preparation stage must succeed before geometry starts; geometry must
succeed before training starts. These submitted jobs do not depend on keeping
SSH open. If a predecessor fails, inspect its error, then resubmit that stage
and downstream stages with new dependency IDs. Do not run two training jobs
against the same output directory. Re-running an identical completed stage
reuses it; changed settings require a new output directory.

## Inspect progress and results

From the same cluster repository:

```bash
source cluster/env.sh
pick_run="$PICK_OUTPUT_ROOT/public10k-balanced2-pres5e-3-fp32"
squeue -u "$USER"
"$PICK_VENV/bin/python" cluster/inspect_run.py "$pick_run"
```

During geometry, inspect `geometry.log` for `ORIGINAL_ANCHORS` progress and
then `geometry-report.json` for the actual anchor counts, retained energy, and
local-rank statistics. During training, follow the log:

```bash
tail -F "$pick_run/train.log"
```

Estimate remaining training time from recent successful updates (excluding
future evaluation, retries, or scheduler delays):

```bash
"$PICK_VENV/bin/python" - "$pick_run" <<'PY'
import json
from pathlib import Path
import statistics
import sys

root = Path(sys.argv[1])
cfg = json.loads((root / 'train-config.json').read_text())
rows = [json.loads(line) for line in (root / 'train.jsonl').read_text().splitlines() if line.strip()]
if not rows:
    raise SystemExit('No successful optimizer updates recorded yet.')
recent = rows[-20:]
seconds = statistics.mean(row['step_seconds'] for row in recent)
remaining = max(0, cfg['updates'] - rows[-1]['step'])
print(f"Latest update: {rows[-1]['step']} / {cfg['updates']}")
print(f'Mean of {len(recent)} recent updates: {seconds:.1f} seconds')
print(f'Estimated remaining training: {remaining * seconds / 3600:.1f} hours')
print(f"Maximum allocated GPU memory: {max(row['peak_cuda_gib'] for row in rows):.2f} GiB")
PY
```

After the benchmark, confirm its saved config is strict fp32, gradients/losses
are finite, and geometry/data counts match the requested protocol. Inspect
component-gradient balance and matching/drift on the new data; the old pilot
does not calibrate this new geometry. The existing probe can measure the
matching, weighted-preservation and reward gradients on four training prompts:

```bash
sbatch "${pick_slurm[@]}" --time=02:00:00 --mem=64G cluster/probe.sbatch \
  --output "$pick_run" --checkpoint "$pick_run/checkpoint-000020" \
  --prompts 4 --phases checkpoint --strict-numerics
```

Once that probe finishes:

```bash
"$PICK_VENV/bin/python" cluster/inspect_followups.py \
  --probe "$pick_run/diagnostics/probe-checkpoint-000020"
```

Check gradient ratios and angles, rather than only the scalar loss ratio. A
few probes are a diagnostic sample, not a population-wide guarantee. If
changing preservation or another setting, make a separate run. If continuing
unchanged, use the same exported variables as above and submit:

```bash
sbatch "${pick_slurm[@]}" --job-name=pickscore-public10k-train --time=3-00:00:00 --mem=64G \
  cluster/gpu.sbatch train10k
```

This resumes from update 20 and evaluates after update 1,250. Do not submit it
while the benchmark is still running. If you reconnect, restore the exports
from the earlier command block first. `--mem=64G` requests host memory, not
GPU memory; choose an appropriate GPU type using your site's allocation options.

After training, generate CPU diagnostics:

```bash
"$PICK_VENV/bin/python" cluster/diagnose_training.py "$pick_run" --window 50
"$PICK_VENV/bin/python" cluster/inspect_run.py "$pick_run"
```

Check actual prompt coverage, clipping, same-protocol PickScore gain and its
paired confidence interval, transport change, drift, diversity, and the
metric/reward calibration. Compare normalized drift per coordinate for analysis
without changing the training loss. Save `request.json`, configs, the data
selection report, geometry report, integrity receipts, `train.jsonl`, evaluation
records, and diagnostics along with checkpoints on the cluster.
Strict runs also save `numerics-*.json` receipts. A completed benchmark is not a
completed experiment, and the 500 repeatedly inspected development prompts are
not an untouched final test.

This is the selective-method launch path. The existing DPO wrapper still uses
the earlier pilot contract; do not treat it as a matched 10k baseline without
updating its data/evaluation contract and batch budget to this new run.
