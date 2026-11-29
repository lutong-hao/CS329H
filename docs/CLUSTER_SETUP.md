# Cluster setup and artifact collection

This guide uses placeholders. Keep actual account names, SSH hostnames, storage
paths, and scheduler allocation details in a local `.env` file or private shell
configuration. `.env` is ignored by Git. Follow your site's policy for installing
software, transferring data, and running compute jobs.

The scripts use Slurm. GPU memory and time requests are starting points; adapt
them to your allocation. The original pilot used a separate environment from
the SFT project and reused its generated teacher images.

## Configure a checkout on the cluster

Clone this branch or transfer the checkout into your project directory. Avoid
copying local environments, model caches, or output directories as source code.
From the remote checkout, set these values in your private configuration:

```bash
export PICK_PROJECT_ROOT="$PWD"
export PICK_TEACHER_TRAIN='/absolute/path/to/teacher_train'
export PICK_TEACHER_VALIDATION='/absolute/path/to/teacher_validation'
export PICK_ACCOUNT='YOUR_SCHEDULER_ACCOUNT'
export PICK_PARTITION='YOUR_PARTITION'
```

Set `PICK_PYTHON` if the allocation's default Python is unsuitable. Use Linux
Python 3.10+ and a CUDA-compatible PyTorch build. Override `PICK_VENV`,
`PICK_OUTPUT_ROOT`, or `PICK_HF_HOME` when environment, output, and cache storage
need different locations. These variables should be exported before submission.

The source teacher directories must contain `run.json`, `metadata.jsonl`, and
their recorded images. The importer validates hashes and preserves the split.
The existing pilot has 500 training and 50 validation prompts, with four teacher
images each; this implementation selects image indices 0 and 1 without reward
filtering. It records null preference labels because these images have no human
comparison labels. The validation set is reused development data.

Create the scheduler log directory, then define submission arguments in Bash:

```bash
mkdir -p logs
pick_slurm=(--account="$PICK_ACCOUNT" --partition="$PICK_PARTITION")
```

Omit account/partition arguments if your site uses defaults. Supply any required
GPU-type constraint through `sbatch`; no personal allocation is embedded in the
public scripts.

## Run setup, preparation, and a smoke test

Submit from the remote repository root:

```bash
setup_id=$(sbatch --parsable "${pick_slurm[@]}" cluster/setup.sbatch) &&
prep_id=$(sbatch --parsable "${pick_slurm[@]}" \
  --dependency="afterok:${setup_id%%;*}" --kill-on-invalid-dep=yes \
  cluster/prepare.sbatch smoke) &&
smoke_id=$(sbatch --parsable "${pick_slurm[@]}" \
  --dependency="afterok:${prep_id%%;*}" --kill-on-invalid-dep=yes \
  cluster/gpu.sbatch smoke)
```

Setup builds the environment on a compute allocation. Preparation imports the
cached images and downloads pinned model files; it needs network access. GPU
stages use the prepared cache offline. The smoke test uses 64 training prompts,
eight held-out prompts, and two optimizer updates. It checks execution and
checkpoint reload, not quality improvement.

```bash
squeue -u "$USER"
tail -F "logs/pickscore-gpu-${smoke_id%%;*}.out"
sacct -j "${setup_id%%;*},${prep_id%%;*},${smoke_id%%;*}" \
  --format=JobID,JobName,State,ExitCode,Elapsed
.venv/bin/python cluster/inspect_run.py output/generated-smoke
```

Stopping `tail` or disconnecting SSH does not cancel submitted batch jobs.
After a failed or timed-out prerequisite, fix the error and submit a new
dependency chain. A scheduler accounting outage does not establish job failure;
check the queue and the saved run status/logs as well.

## Fit geometry and train the pilot

After the smoke test completes successfully:

```bash
pilot_prep_id=$(sbatch --parsable "${pick_slurm[@]}" cluster/prepare.sbatch pilot)
geometry_id=$(sbatch --parsable "${pick_slurm[@]}" \
  --dependency="afterok:${pilot_prep_id%%;*}" --kill-on-invalid-dep=yes \
  --time=02:00:00 cluster/gpu.sbatch geometry)
```

Inspect `output/generated-pilot` after geometry completes. Expect
`ready_for_training`; review the fitted rank and held-out retained energy before
submitting training:

```bash
.venv/bin/python cluster/inspect_run.py output/generated-pilot
train_id=$(sbatch --parsable "${pick_slurm[@]}" cluster/gpu.sbatch train)
```

The default pilot trains for 100 updates. Completed stages are reused when
resuming with unchanged settings. Training checkpoints preserve LoRA, optimizer,
scaler, and RNG state. FP16 overflow retries replay the same random inputs and
are recorded separately from successful updates. Persistent non-finite values
stop the run. A failure before the first checkpoint restarts training from its
beginning; logs are preserved by the runner.

## Create an independent variant and inspect its gradients

Use a new output directory. The following example reuses frozen inputs from an
existing pilot, with learning rate `1e-5`, preservation weight `0.01`, and 1,000
updates. It starts a fresh adapter rather than continuing the source optimizer:

```bash
pick_source="$PICK_PROJECT_ROOT/output/generated-pilot"
pick_output="$PICK_PROJECT_ROOT/output/generated-pilot-lr1e-5-pres1e-2-u1000"
pick_prepare_id=$(sbatch --parsable "${pick_slurm[@]}" \
  cluster/variant_prepare.sbatch "$pick_source" "$pick_output" 0.01 1000) &&
pick_train_id=$(sbatch --parsable "${pick_slurm[@]}" \
  --dependency="afterok:${pick_prepare_id%%;*}" --kill-on-invalid-dep=yes \
  cluster/variant.sbatch "$pick_output") &&
pick_probe_id=$(sbatch --parsable "${pick_slurm[@]}" \
  --dependency="afterok:${pick_train_id%%;*}" --kill-on-invalid-dep=yes \
  cluster/probe.sbatch --output "$pick_output")
```

Preparation refuses to overwrite an existing destination. For interrupted
training, resubmit only `cluster/variant.sbatch` with the same output path. Give
a repeated probe a new destination if its prior report directory exists.

```bash
.venv/bin/python cluster/inspect_run.py "$pick_output"
.venv/bin/python cluster/diagnose_training.py "$pick_output"
```

The probe checks first-pass/replay features and per-term gradients on fixed
prompts. Curves use different prompts/noises across training steps; a falling
loss or a smaller scalar loss ratio alone does not establish reward improvement.
The ordinary evaluation reports the final checkpoint only, even when
intermediate checkpoints have been saved.

## Collect artifacts from a local terminal

Run the collector on your laptop, where SSH can prompt for authentication.
Supply your connection details privately; the following values are placeholders:

```bash
export PICK_REMOTE='YOUR_USER@YOUR_TRANSFER_HOST'
export PICK_REMOTE_ROOT='/absolute/path/to/cluster/project/output'
python3 cluster/collect_training_artifacts.py \
  --remote "$PICK_REMOTE" --remote-root "$PICK_REMOTE_ROOT" --inventory-only
python3 cluster/collect_training_artifacts.py \
  --remote "$PICK_REMOTE" --remote-root "$PICK_REMOTE_ROOT" --checkpoint-mode final
```

The first command records sizes without downloading. The second downloads all
regular run files with the final checkpoint from each run. Use
`--checkpoint-mode all` for intermediate checkpoints too. The collector checks
free disk space before transfer. It writes inventory and verification results
under ignored `output/.collection/`, and matching scheduler logs under
`output/cluster-logs/`. A partial collection exits with code 1 and identifies
missing files or unresolved symlinks. Referenced images outside the selected
run directories are not downloaded automatically. The cluster is never modified.

## Publish a compact, sanitized bundle

Wait for transfers to finish before packaging. Preserve private original
downloads under ignored `output/` and keep personal connection details out of
Git. From a Python environment with matplotlib installed:

```bash
python scripts/package_training_artifacts.py --project-root .. \
  --output results/training-artifacts-refreshed
```

The packager writes a new directory and refuses to overwrite an existing bundle.
It records missing artifacts and derivation/redaction provenance. Inspect the
new manifests before committing. Share model weights and full image caches
through a suitable private archive with checksums; compact reports belong in
the Git results directory.
