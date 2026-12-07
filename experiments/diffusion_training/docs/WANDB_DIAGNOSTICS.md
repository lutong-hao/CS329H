# Optional W&B diagnostics

The exporter reads saved experiment logs in a separate process. It does not alter
training, start GPU work, load model weights, or change scientific output files.
W&B failures stop only the exporter. Existing local logs remain the source of
record. The project link selects the destination; creating an account does not
automatically connect existing jobs.

Only these additive files are required while existing cluster jobs are running:

- `cluster/wandb_metrics.py`
- `cluster/wandb_metrics.sbatch`
- `cluster/requirements-wandb.txt`
- `distillation/wandb_payloads.py`
- `docs/WANDB_DIAGNOSTICS.md`

From the local repository root, replace `USER`, `TRANSFER_HOST`, and
`REMOTE_PROJECT` before copying those files. Do not transfer the whole source
tree over a running experiment.

```bash
rsync -avR \
  cluster/wandb_metrics.py \
  cluster/wandb_metrics.sbatch \
  cluster/requirements-wandb.txt \
  distillation/wandb_payloads.py \
  docs/WANDB_DIAGNOSTICS.md \
  USER@TRANSFER_HOST:REMOTE_PROJECT/
```

On the cluster, change to the repository root. Create the separate environment
in a CPU allocation; package installation can exceed login-node limits. Replace
the account and partition placeholders with your cluster's values. This inline
job needs no additional setup script and also repairs an incomplete
`.wandb-venv` without deleting it:

```bash
mkdir -p logs
sbatch --account=YOUR_GROUP --partition=YOUR_PARTITION \
  --job-name=wandb-setup --nodes=1 --ntasks=1 \
  --cpus-per-task=2 --mem=8G --time=01:00:00 \
  --output=logs/wandb-setup-%j.out <<'SH'
#!/usr/bin/env bash
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the repository root}"
.venv/bin/python -m venv --without-pip .wandb-venv
.wandb-venv/bin/python -m ensurepip --upgrade
.wandb-venv/bin/python -m pip install -r cluster/requirements-wandb.txt
.wandb-venv/bin/wandb --version
echo WANDB_SETUP_COMPLETE
SH
```

Check `squeue -u "$USER"` and `tail -n 40 logs/wandb-setup-*.out`. Wait for
`WANDB_SETUP_COMPLETE` in the new job's log before continuing. A `Killed`
message followed by missing `pip` or `wandb` usually means environment creation
was interrupted; that message alone does not identify why the process was
killed. The setup job installs only into `.wandb-venv`, leaving the CUDA training
environment and its installed packages unchanged.

Open the [W&B API-key page](https://forge.coreweave.com/wandb/authorize) in your
browser and sign in to the account that can access the destination project.
Create or copy a key there. Then run this interactively in your cluster terminal:

```bash
.wandb-venv/bin/wandb login --host https://api.forge.coreweave.com
```

The optional dependency is pinned to `wandb==0.31.2`. Enter the API key in the
interactive login prompt; do not commit it, put it in a submission command, or
paste it into chat. The API host differs from the browser project URL. Replace
the placeholders below with the project link, preserving URL-encoded spaces.
Use plain URLs in shell commands, never Markdown's `[label](url)` syntax:

```bash
export WANDB_PROJECT_URL='https://forge.coreweave.com/wandb/ENTITY/PROJECT'
```

Inspect a payload before sending it. Dry-run is the default and needs only the
Python standard library; it imports no W&B SDK, creates no export state, and
makes no network writes:

```bash
python3 cluster/wandb_metrics.py \
  --runs output/public5k64-inputs-256-min14-fp32
```

The input run can provide geometry metrics once its reports exist. The exporter
does not parse console download progress or reconstruct missing diagnostic
reports. Training curves appear only after successful optimizer updates have
been written to `train.jsonl`.

For a snapshot of the three training runs, submit the uploader in a CPU
allocation as well. A successful login or a printed W&B run URL only confirms
initialization; it does not confirm that the metrics finished uploading:

```bash
mkdir -p logs
sbatch --account=YOUR_GROUP --partition=YOUR_PARTITION \
  --job-name=metrics-snapshot --nodes=1 --ntasks=1 \
  --cpus-per-task=2 --mem=8G --time=00:30:00 \
  --output=logs/metrics-snapshot-%j.out <<'SH'
#!/usr/bin/env bash
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the repository root}"
.wandb-venv/bin/python -u cluster/wandb_metrics.py --upload \
  --runs \
  output/public5k64-pres1e-2-256-min14-fp32 \
  output/public5k64-pres5e-3-256-min14-fp32 \
  output/public5k64-dpo-cover-beta5000-lr1e-5-256-min14-fp32
echo WANDB_UPLOAD_COMPLETE
SH
```

Wait for `WANDB_UPLOAD_COMPLETE` in the job's log. `EXPORT_PROGRESS` is printed
before the SDK finishes flushing, so it alone is not completion confirmation.
For the command above, `WANDB_PROJECT_URL` must already be exported in the
submission shell. The job uses the credentials saved by interactive login.

If an upload is killed immediately after printing its run URL, its local resume
receipt may not have been written yet. A deliberate fresh export, adding
`--revision cpu-retry` to the Python command inside the CPU job, avoids claiming
that incomplete remote run. It creates a separate run and leaves the interrupted
run untouched. Keep the new export receipts and reuse the same revision for
ordinary later uploads. No source results or model checkpoints need to change.

To watch the same saved files, use the follower wrapper below. Its Python
command uses `--follow`; a direct invocation can use `--follow --max-seconds
86400` to poll for up to one day every 30 seconds, with a corresponding Slurm
time allocation. The default duration is one hour; the maximum is seven days.
`--poll-seconds` changes the polling interval.
Follow mode waits for absent future output directories without creating them.
Snapshot mode requires a recognizable saved experiment configuration.

The follower is a separate process. An interactive SSH disconnect can stop it;
run it in a persistent session or a separate CPU batch job when needed. It
requires no GPU. Restarting the exporter is supported and does not restart
training.

To keep the follower running after disconnecting, submit its CPU-only wrapper
from the repository directory after logging in. Set the account and partition
for your cluster. This one job can watch all three future runs without creating
their output directories or submitting training:

```bash
mkdir -p logs
sbatch --account=YOUR_GROUP --partition=YOUR_PARTITION \
  cluster/wandb_metrics.sbatch \
  output/public5k64-pres1e-2-256-min14-fp32 \
  output/public5k64-pres5e-3-256-min14-fp32 \
  output/public5k64-dpo-cover-beta5000-lr1e-5-256-min14-fp32
```

The wrapper requests one CPU, 2 GiB of host memory, and a seven-day limit.
It polls for at most 604,000 seconds, leaving time to flush before the limit.
`PICK_METRICS_SECONDS` can reduce that duration. Its Slurm log is
`logs/metrics-export-JOBID.out`; the exporter prints progress when rows arrive.
Automatic system-metric collection is disabled, so displayed GPU memory and
update times come from the original training log, not the CPU uploader.

Uploaded data consists of finite scalar values and a strict configuration
allowlist:

- `train/`: OT loss, transport, raw and weighted preservation, PickScore, drift,
  unscaled pre-clipping gradient norm, clipping flag, update time, GPU memory,
  and selected common optimizer diagnostics.
- `train/dpo/`: DPO loss, logit, implicit accuracy, denoising MSE values, and
  selected processed-image counts. DPO loss is kept distinct from OT loss.
- `eval/`: mean values and 95% confidence interval endpoints for PickScore gain,
  win fraction, drift, transport, diversity, and available paired comparisons.
- `geometry/`: rank, dimensions, anchor/comparison counts, and retained gradient
  energy where those fields exist in the saved report.
- `diagnostics/` and `probe/`: selected aggregate sampling, scalar loss-balance,
  and component-gradient norm/cosine measurements from recognized reports.

The extractor excludes raw prompts, prompt identifiers, per-image seed lists,
paths, usernames, arbitrary free text, custom model identifiers, source code,
images, checkpoints, and full report/log files. Only explicitly recognized
public model identifiers and categorical config values are allowed. Unsupported
fields are omitted. Warnings remain local. The SDK disables console capture,
code and Git collection, system statistics, machine information, and environment
metadata collection; ordinary SDK-generated information such as SDK versions or
logging timestamps may still be present. This is not a zero-metadata claim.

Successful update records are deduplicated by step, with the last complete valid
row winning. Partial and nonfinite rows are skipped. Clipping flags use the
repository's unscaled total gradient norm, not AMP retry-event values. Scalar
loss ratios do not establish relative component-gradient contributions.

Each resolved source path, project destination, and export revision determines a
stable W&B run ID. Local export receipts and SDK state live under
`output/wandb-exports/`, separate from source runs. Keep that directory to resume
an export. Receipts bind the intended config and historical values before
submission; the server's resumed history step controls resending. Concurrent
exporters for the same run are rejected. Changing or truncating previously
exported history stops export instead of silently rewriting it. If that change
is intentional, choose a new `--revision`, for example `--revision v2`, to create
a separate W&B run. Copying an experiment to another local path also creates a
different run ID. An existing remote run without its local receipt is not
silently adopted.

W&B's “finished” state means that the exporter has finished, not necessarily that
model training has completed. Inspect the summary fields
`export/source_training_complete`, `export/source_benchmark_complete`, and
`export/source_failed`, together with the cluster job state. Follow mode stops
when all selected sources have terminal status or its time limit expires; a
20-update benchmark is a terminal stage and a later full-training continuation
needs the exporter started again. These development results and single training
seeds remain preliminary, regardless of how they are displayed in W&B.
