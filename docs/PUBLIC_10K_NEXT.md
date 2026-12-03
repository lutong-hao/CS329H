# Public 10k data and the two training runs

Use this workflow for the next experiment. It prepares one reusable input bank,
checks full versus truncated backpropagation, and trains two fresh adapters:
matching-only and matching with preservation weight `0.001`. The older
[0.005 preset](PUBLIC_10K_RUN.md) remains available for reproducibility; its
weight was provisional and was not tested in the completed controls.

For the matched **PickScore-labeled Diffusion DPO** baseline on these same
10,000 pairs and at the same 256px student/evaluation resolution, use
[PUBLIC_10K_DPO.md](PUBLIC_10K_DPO.md). Its separate benchmark/continuation
launcher reuses this input bank and does not submit either OT variant.

## What the diagnostics change

The completed 20-update strict-fp32 controls used four fixed training prompts.
They are optimization checks, not generalization estimates:

| Control | Fixed-case PickScore gain | Transport reduction | Raw outside-subspace drift | Updates clipped |
|---|---:|---:|---:|---:|
| Matching, preservation 0 | +0.0406 | 10.99% | 11.95 | 85% |
| Matching, preservation 0.001 | −0.0209 | 3.21% | 5.15 | 80% |
| Matching, preservation 0.01 | −0.0604 | 5.19% | 11.60 | 100% |
| Direct reward, preservation 0 | +0.0021 | 8.38% | 11.97 | 100% |

These favor testing matching-only alongside a weaker preservation control.
They do not establish either as optimal. Preservation remains the existing
raw squared feature drift outside U; there is no hidden dimension normalization.
Clipping stays at **1.0** because no alternative threshold was tested.

One preservation-0.01 update predicted a +0.1026 score change along the actual
Adam displacement; its measured frozen-prefix change was +0.1017, but the
full-trajectory change was −0.00645. This shows that truncating the derivative
can omit a material effect. A direct-reward update also disagreed with its
prediction with the prefix frozen, so truncation is not the only issue.

The new controls compare backward passes through **8 versus all 10 denoising
steps**. They also measure 1, 0.5, 0.25 and 0.1 times the actual Adam displacement
with the pre-update prefix fixed. These measurements restore the accepted
parameters, optimizer state and RNG afterward; they do not change training.
Full 10-step backpropagation is the candidate default for the two larger runs,
subject to inspecting these controls. It has not yet been validated on the GPU.

## Shared data and settings

| Setting | Value |
|---|---|
| Training / development data | 10,000 / 500 unique normalized prompts, two public images per prompt |
| Dataset | Pinned `liuhuohuo2/pick-a-pic-v2`, revision `f602d48e244a68f04e9bcb6ca2a9ed5bcb578576` |
| Selection | Both generator names start with `stable-diffusion-xl`; binary non-tie human labels; disjoint prompts, image IDs and decoded pixels |
| Geometry | 2 public + 2 original SD1.5 anchors per prompt; frozen rank-64 U |
| Model / generation | SD1.5 UNet LoRA rank 8; 256 px; 10 DDIM steps; guidance 7.5 |
| Computation | Strict fp32, activation checkpointing, clipping 1.0 |
| Optimizer | Learning rate `1e-5`; preservation 0 versus 0.001 |
| Images per prompt objective | 4 student versus 2 public teacher images |
| Accumulation | 8 separate prompt objectives per update: 32 student images |
| Training budget | 1,250 successful updates: one shuffled epoch over 10,000 prompts |
| Development evaluation | 4 matched samples per prompt, same prompts/noises/settings for both adapters |

Each H_c uses **four anchor gradients for its own prompt**, not 10,000
comparisons. Its rank is at most four. Global H and U use **40,000 training
anchor gradients**. Development prompts do not fit H/U or receive optimizer
updates. Original SD1.5 anchors are separate from the two-image teacher bank.
More comparisons improve global geometry estimation; they do not increase
the number of anchors in an individual H_c.

Both public images, **including the human loser**, are equally weighted OT
targets. Human labels do not weight this objective or its geometry. This
compares two variants of distribution matching, not two preference objectives.
Inspect teacher-versus-original reward separation and label/PickScore agreement
before assuming the targets offer a reward improvement. These are SDXL-family
images, including beta models, not exclusively SDXL 1.0.

The effective batch is processed by replaying individual image backward passes;
32 images are not held in GPU memory simultaneously. Accumulation reduces
gradient variance but does not fix the two-teacher-image sampling limitation.
The serialized student checkpoint variant is still named `fp16` to preserve
the same starting weights; computation uses fp32.

All downloads, images and checkpoints stay on the cluster. Metadata preflight
reads no JPEG columns, but the subsequent image scan can transfer much more
than the 21,000 retained teacher images. It fails if exact quotas cannot be
met. The 21,000 original-student anchor tensors alone take about 15.4 GiB,
before teacher JPEGs, model caches and other outputs. Each training variant
copies the teacher bank and frozen geometry; it does not copy the original
anchor-image cache. Check available cluster storage before preparation.

## 1. Transfer the updated code from your computer

Run this in a **local terminal**, from this clone. The existing private `.env`
must define `PICK_REMOTE` and `PICK_REMOTE_ROOT`, with the latter ending in
`/output`. This transfers source only:

```bash
source .env
: "${PICK_REMOTE:?Set PICK_REMOTE in .env}"
: "${PICK_REMOTE_ROOT:?Set PICK_REMOTE_ROOT in .env}"
PICK_REMOTE_REPO="${PICK_REMOTE_ROOT%/output}"
test "$PICK_REMOTE_REPO" != "$PICK_REMOTE_ROOT" && \
rsync -av --exclude='__pycache__/' --exclude='*.pyc' --exclude='.DS_Store' \
  distillation cluster scripts docs requirements.txt \
  "$PICK_REMOTE:$PICK_REMOTE_REPO/"
```

## 2. Prepare data and geometry on the cluster

Run all remaining commands in the **logged-in cluster terminal**, from the
repository containing `cluster/`. Use your actual Slurm account and partition.
The existing `.venv` from the completed experiments is required.

```bash
export PICK_ACCOUNT=your_account
export PICK_PARTITION=your_partition
source cluster/env.sh
bash cluster/public10k.sh prepare
```

This submits a CPU data/cache/tokenizer-audit job and a GPU geometry job with
an `afterok` dependency. No optimizer job is queued by this action. The input
directory is `output/public10k-inputs-fp32`. The initial time allowances are
24 hours for each stage; these are limits, not measured completion estimates.
SSH can disconnect after successful submission without stopping the jobs.

Check progress:

```bash
squeue -u "$USER"
bash cluster/public10k.sh inspect
```

Before geometry starts, inspect the printed data job's `logs/` file if no status
report is available. Preparation writes `public-preflight.json`, the selected
manifest and `data-audit.json`. The audit checks counts/provenance and reports
actual token-length/truncation rates for the cached student and reward
tokenizers. It does not filter prompts. Geometry writes `geometry-report.json`,
including anchor counts, retained energy, local spectra/ranks, and
`source_reward_separation`. Geometry is ready when `geometry.complete` exists.

If a compatible strict-fp32 public 10k geometry already exists, reuse it rather
than running `prepare` again. In that case, set an absolute
`PICK_PUBLIC10K_SOURCE` to that run, then start at the next step. The launcher
checks the expected data budget and geometry settings; variant creation also
verifies the frozen files and image hashes.

### Recovery from a shutdown crash after preflight

A preparation attempt reached 10,000/500 metadata candidates and saved
`public-preflight.json`, then aborted during Python finalization with
`PyGILState_Release`. The reported environment was Python 3.11.14,
datasets 4.8.5, PyArrow 26.0.1, fsspec 2026.2.0 and huggingface-hub 0.36.2.
This resembles the background Parquet-read shutdown failure reproduced with
Python 3.11/PyArrow 26.0.1 in [datasets issue 8793](https://github.com/huggingface/datasets/issues/8793).
It does not identify a training-gradient problem; preparation stopped before
the full image-selection stage.

Both public streaming consumers now use
`ParquetFragmentScanOptions(pre_buffer=False)` and explicitly close their
iterators before publishing completed results. This disables Parquet
background pre-buffering, not the seeded shuffle or selection filters. It may
reduce read throughput. The loader option requires datasets >=4.2; the
reported 4.8.5 environment already supports it. No package downgrade is needed
to apply this mitigation. See the [versioned loader source](https://raw.githubusercontent.com/huggingface/datasets/4.8.5/src/datasets/packaged_modules/parquet/parquet.py)
and [Arrow option documentation](https://arrow.apache.org/docs/python/generated/pyarrow.dataset.ParquetFragmentScanOptions.html).

Keep the saved report: preparation validates and reuses it without importing
the streaming libraries. Transfer the updated source using step 1. If an
earlier retry is already running, let it finish before applying code changes
or submitting another attempt. After a failed attempt has exited, run
`bash cluster/public10k.sh prepare` again to create fresh preparation/geometry
job IDs. A new image scan prints `PUBLIC_STREAM parquet_pre_buffer=False`.
The native shutdown failure still needs confirmation on the cluster; local
tests cover loader options, cleanup/error paths and preserved cache behavior.
No failures are ignored or converted into successful jobs.

## 3. Compare the backward paths before the larger runs

After geometry completes:

```bash
bash cluster/public10k.sh controls
```

This submits three 20-update controls for each backward length: matching-only,
preservation 0.001 and direct reward. Each uses the same four fixed prompts,
four student images per prompt, initialization seed and noises. The two arrays
run sequentially with `%1`, allowing at most one control GPU task at a time.
Each task has a four-hour allowance. A pending `JobArrayTaskLimit` reason for
other elements is expected with this concurrency limit.

After they finish:

```bash
bash cluster/public10k.sh inspect
```

Reports are under `output/public10k-backprop-controls/grad8/` and `grad10/`.
The inspector may report `selective-pres1e-2` as unavailable: that control is
intentionally omitted in this round. Compare actual initialization hashes and
plans across all six reports, rather than relying only on the seed:

```bash
"$PICK_VENV/bin/python" - "$PICK_OUTPUT_ROOT/public10k-backprop-controls" <<'PY'
import json, sys
from pathlib import Path
root = Path(sys.argv[1])
reports = [json.loads((root / f'grad{steps}' / name / 'report.json').read_text())
           for steps in (8, 10)
           for name in ('selective-pres0', 'selective-pres1e-3', 'reward-pres0')]
print('All complete:', all(r['status'] == 'complete' for r in reports))
print('Identical initial adapters:', len({r['initial_adapter_sha256'] for r in reports}) == 1)
print('Identical prompt/noise plans:', all(r['plan'] == reports[0]['plan'] for r in reports))
PY
```

Inspect matching improvement, score gain, drift, component-gradient alignment
and the actual frozen-prefix/full-trajectory changes. At 10 backward steps,
there is no omitted denoising prefix; frozen/full measurements should agree
within numerical tolerance. Under
`latest_training_update.frozen_prefix_update.scale_check.records`, smaller
fractions should move toward the first-order prediction if finite-step
curvature explains the discrepancy. Persistent disagreement at useful signal
sizes needs investigation before scaling. Smaller fractions that round away
or fall into numerical noise are not validation.

These controls use one fixed prompt per update; the subsequent benchmark tests
the actual eight-prompt accumulated training path. Full backpropagation does
not guarantee reward gain, and matching improvement need not improve reward.

## 4. Benchmark both training configurations

After reviewing the controls, the candidate shared settings are:

```bash
export PICK_TRAIN_GRADIENT_STEPS=10
export PICK_TRAIN_LEARNING_RATE=1e-5
bash cluster/public10k.sh benchmark matching
bash cluster/public10k.sh benchmark pres1e-3
```

Each action first submits CPU variant preparation, then a GPU job capped at
**20 successful updates**. The saved total budget remains **1,250**. The two
benchmark jobs are independent and may run simultaneously; to use at most one
GPU, wait for the first benchmark to complete before submitting the second.
Each gets a four-hour GPU allowance. Host memory `--mem=64G` is not a GPU VRAM
request; actual VRAM and speed must be measured.

The training directories are:

- `output/public10k-matching-g10-lr1e-5-fp32`
- `output/public10k-pres1e-3-g10-lr1e-5-fp32`

The variants start fresh and share the frozen data/geometry, initialization
seed, shuffled prompt schedule and evaluation protocol. Only preservation
weight differs. The controls' trained adapters are not used as initialization.
If the controls motivate another learning rate or backward length, set those
exports identically for both before creating variants; their default output
names include these settings. Never edit an existing resolved config.

Check both benchmarks:

```bash
bash cluster/public10k.sh inspect matching
bash cluster/public10k.sh inspect pres1e-3
```

Expect `benchmark_complete`, finite logs, the intended settings, and a
`checkpoint-000020` containing adapter, Adam and RNG states. These checkpoints
must stay on the cluster for exact continuation. Estimate remaining training
from the actual accumulated updates:

```bash
"$PICK_VENV/bin/python" - "$PICK_OUTPUT_ROOT" <<'PY'
import json, os, statistics, sys
from pathlib import Path
for method in ('matching', 'pres1e-3'):
    steps = os.environ.get('PICK_TRAIN_GRADIENT_STEPS', '10')
    lr = os.environ.get('PICK_TRAIN_LEARNING_RATE', '1e-5')
    root = Path(sys.argv[1]) / f'public10k-{method}-g{steps}-lr{lr}-fp32'
    rows = [json.loads(s) for s in (root / 'train.jsonl').read_text().splitlines() if s.strip()]
    seconds = statistics.mean(r['step_seconds'] for r in rows[-20:])
    remaining = max(0, 1250 - rows[-1]['step'])
    print(method, 'seconds/update:', round(seconds, 1),
          'remaining training hours:', round(remaining * seconds / 3600, 1),
          'peak allocated GPU GiB:', round(max(r['peak_cuda_gib'] for r in rows), 2))
PY
```

This excludes evaluation, queueing, retries and startup. Compare timings on the
same GPU type. There is no measured strict-fp32 full-backpropagation estimate
yet; previous fp16 pilot timings do not establish this run's speed.

## 5. Resume both to the full budget

After the benchmarks finish and their timing/memory/results are acceptable:

```bash
export PICK_TRAIN_WALLTIME=3-00:00:00
bash cluster/public10k.sh train matching
bash cluster/public10k.sh train pres1e-3
```

Adjust this time allowance to the benchmark estimate and cluster limits. Keep
the same gradient-step/learning-rate exports from variant creation, including
after reconnecting. Each run resumes its own optimizer/RNG state from update
20 and continues to 1,250; it does not start another 1,250 updates. Evaluation
then runs automatically with matched original/adapted generation settings.
As with benchmarks, submit the second only after the first completes if you
want to use at most one GPU. Do not submit two jobs to the same run directory.

Use `inspect matching` and `inspect pres1e-3` for final reports. Compare paired
development PickScore gains, transport changes, drift, diversity and clipping,
not the final sampled training loss alone. These 500 prompts are development
data, and PickScore supplies both geometry and evaluation. A final quality
claim still needs an untouched test, independent evaluation and more training
seeds. Keep data/geometry and checkpoints on the cluster; download small
reports/curves first.
