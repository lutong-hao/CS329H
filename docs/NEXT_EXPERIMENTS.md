# Next experiments: fixed training cases and matched DPO

These runs are prepared but have no new GPU results yet. Unattended SSH
authentication did not succeed, so submit the jobs from an authenticated cluster
terminal. The fixed-training diagnostics reuse
`generated-pilot-lr1e-5-pres1e-2` (pilot C); the 1,000-update DPO comparison uses
`generated-pilot-lr1e-5-pres1e-2-u1000` (pilot D). They share the same frozen
geometry, training data, and model pins. Neither new run requires an old adapter
or optimizer checkpoint. Keep the source configs, training data, geometry,
feature bank, and pinned model cache available. Use the original cluster runs, not the
redacted reports published on GitHub. Both wrappers use the existing Python
environment and model cache offline.

## 1. Update the code in your open cluster terminal

In the cluster terminal where you are already logged in, enter the existing
repository. Replace the placeholder URL below with the exact commit archive
URL supplied in chat. The commit pins the code version for these experiments.

```bash
cd /path/to/cluster/repository
(
  set -euo pipefail
  PICK_CODE_ARCHIVE_URL='https://github.com/OWNER/REPO/archive/COMMIT.tar.gz'
  PICK_CODE_ARCHIVE=$(mktemp)
  trap 'rm -f "$PICK_CODE_ARCHIVE"' EXIT
  curl -fL "$PICK_CODE_ARCHIVE_URL" -o "$PICK_CODE_ARCHIVE"
  tar -xzf "$PICK_CODE_ARCHIVE" --strip-components=1 --wildcards \
    '*/distillation/*' '*/cluster/*'
)
```

This replaces implementation files under `distillation/` and `cluster/` only.
Existing data, model caches, outputs, original reports, and the private `.env`
stay in place. The subshell stops on a failed download or extraction without
closing your login shell. Proceed to step 2 only after this block succeeds.

### Optional alternative: transfer from your Mac

From the local repository in a Mac terminal, load your private `.env`. In the
existing collection setup, `PICK_REMOTE_ROOT` names the remote **output**
directory and ends with `/output`; the code belongs one directory above it.
Keep the connection values private.

```bash
cd /path/to/local/repository
source .env
: "${PICK_REMOTE:?Set PICK_REMOTE in .env}"
: "${PICK_REMOTE_ROOT:?Set PICK_REMOTE_ROOT in .env}"
PICK_REMOTE_REPO="${PICK_REMOTE_ROOT%/output}"
test "$PICK_REMOTE_REPO" != "$PICK_REMOTE_ROOT" && \
rsync -av --exclude='__pycache__/' --exclude='*.pyc' --exclude='.DS_Store' \
  distillation cluster scripts docs requirements.txt \
  "$PICK_REMOTE:$PICK_REMOTE_REPO/"
```

If the suffix check fails, set `PICK_REMOTE_REPO` to the remote repository
directory explicitly before transferring. This copies source files only; it
does not transfer `.env`, models, checkpoints, or image caches.

## 2. Run the three fixed-training diagnostics

In a Bash terminal on the cluster, enter the repository that already contains
the prepared environment and source data. Reuse your private `PICK_ACCOUNT`
and `PICK_PARTITION` values from the [cluster setup](CLUSTER_SETUP.md); leave
them unset only if the scheduler's defaults provide the intended GPU allocation.
Add any site-specific GPU-type constraint to the submission arguments.

```bash
cd /path/to/cluster/repository
source cluster/env.sh
pick_slurm=()
if [[ -n "${PICK_ACCOUNT:-}" ]]; then
  pick_slurm+=(--account="$PICK_ACCOUNT")
fi
if [[ -n "${PICK_PARTITION:-}" ]]; then
  pick_slurm+=(--partition="$PICK_PARTITION")
fi
PICK_DIAG_SOURCE="$PICK_OUTPUT_ROOT/generated-pilot-lr1e-5-pres1e-2"
PICK_DIAG_OUTPUT="$PICK_OUTPUT_ROOT/fixed-training-diagnostics"
mkdir -p logs
sbatch "${pick_slurm[@]}" --array=0-2%1 cluster/controlled.sbatch \
  "$PICK_DIAG_SOURCE" "$PICK_DIAG_OUTPUT"
```

Use a new output name for another attempt. The array runs three fresh LoRA
adapters on the same four **training** prompts and two fixed generation seeds
per prompt for 100 updates at learning rate `1e-5`. One prompt is used per
successful update in round-robin order. The prompts and noise stay fixed so
before/after changes can be compared on the same cases. The array limit `%1`
runs one task at a time. All three use the source run's gradient cutoff: the
final eight of ten denoising steps.

| Array task / output subdirectory | Objective | Question |
|---|---|---|
| 0 / `selective-pres1e-2` | Selective transport + preservation weight `0.01` | Can the existing objective fit a tiny fixed training set? |
| 1 / `selective-pres0` | Selective transport, preservation weight `0` | Does removing preservation help transport fit or reward? |
| 2 / `reward-pres0` | Negative PickScore, preservation weight `0` | Can the same differentiable sampling path increase PickScore on these cases? |

Each subdirectory contains `report.json`, `diagnostic-config.json`,
`train.jsonl`, and `fixed-evaluation.jsonl`; `amp-retries.jsonl` appears if
precision retries occur. Full fixed-set evaluations include step 0 and every
10 updates; component-gradient probes include steps 0, 25, 50, 75, and 100.
The wrapper saves reports rather than another collection of checkpoints.

These are optimization diagnostics, not held-out quality comparisons. Inspect
the initial/final fixed-case reward, transport, drift, and update logs. A lower
transport loss without higher reward points to a mismatch worth investigating;
it does not by itself establish why the full pilot failed. If the direct-reward
control also struggles, inspect its gradients, replay, precision, and learning
rate before assigning the outcome to transport geometry. The objective scales
differ, so one shared learning rate is a diagnostic starting point, not proof
of equal optimization difficulty. Frequent clipping
alone is not evidence of an implementation bug. Differences in scalar loss
magnitude do not measure component-gradient balance.

## 3. Run the matched DPO baseline

From the same authenticated cluster terminal:

```bash
PICK_DPO_SOURCE="$PICK_OUTPUT_ROOT/generated-pilot-lr1e-5-pres1e-2-u1000"
PICK_DPO_OUTPUT="$PICK_OUTPUT_ROOT/dpo-pickscore-u1000-beta5000"
sbatch "${pick_slurm[@]}" cluster/dpo.sbatch \
  "$PICK_DPO_SOURCE" "$PICK_DPO_OUTPUT" 1000 5000
```

The final two arguments are the update count and DPO beta; their defaults are
`1000` and `5000`. The wrapper sets learning rate `1e-5` and accumulation to
one pair per update. Use a new output directory for a different setting. The job
prepares pair labels on CPU, trains a fresh adapter on GPU, then evaluates it
with the source run's matched evaluation settings. It references the existing
images and geometry rather than duplicating them.

For an optional shorter 100-update pipeline check, pair it with pilot C instead:

```bash
sbatch "${pick_slurm[@]}" cluster/dpo.sbatch \
  "$PICK_DIAG_SOURCE" "$PICK_OUTPUT_ROOT/dpo-pickscore-u100-beta5000" 100 5000
```

That shorter run is not an equal-update-budget comparison with pilot D.

The preference winner in each training pair is selected by the existing frozen
PickScore scores. These are **model-generated preference labels**, not human
preferences; exact score ties are excluded and held-out pairs are never used
for training labels. DPO trains on denoising errors relative to the frozen
original student; it does not use the selective transport or preservation loss.
The baseline uses the source run's pinned SD1.5 model, LoRA rank 8,
and 256-pixel resolution. Evaluation uses the same 50 development prompts,
two paired generation seeds per prompt, 10 DDIM steps, guidance 7.5, and
differentiable tensor PickScore preprocessing as the subspace runs. Original
and adapted outputs use matching prompt/noise settings.

After training, inspect these files under
`dpo-pickscore-u1000-beta5000/matched-evaluation/`:

| File | Purpose |
|---|---|
| `evaluation-contract.json` | Records the source evaluation settings and inputs used for matching. |
| `evaluation-report.json` | Aggregate reward, win fraction, transport, drift, and uncertainty. |
| `evaluation.jsonl` | Prompt-level records and paired samples for follow-up analysis. |
| `matched-comparison.json` | The comparison with the source evaluation. |
| `preview/` | A few saved example images, not a representative quality benchmark. |

The DPO run root also saves `preferences.jsonl`,
`preference-provenance.json`, `dpo-config.json`, `train.jsonl`, and `status.json`.
It saves one final adapter under `checkpoint-001000/`, not optimizer
checkpoints at every update. The recorded label counts and provenance describe
the actual training pairs after tie exclusion.

This makes DPO and the subspace runs comparable under a shared evaluation
protocol. It does not make training budgets identical: equal updates or pair
counts are not equal compute, and the training objectives and diffusion-time
sampling differ. Compare the 1,000-update DPO result primarily with pilot D,
while reporting runtime and the training settings. The default command's
`matched-comparison.json` compares with source pilot D; the optional 100-update
command compares with C. Beta `5000` is a starting
configuration, not a demonstrated optimum. Because the labeler and evaluator
are both PickScore, gains do not establish independent human preference gains.

This implementation follows the diffusion preference-learning formulation in
the [Diffusion-DPO paper](https://arxiv.org/abs/2311.12908); the
[official implementation](https://github.com/SalesforceAIResearch/DiffusionDPO)
is the reference for the method. The local SD1.5 LoRA experiment is a matched
baseline for this project, not a reproduction of the paper's full experiment.

## 4. Review before expanding the experiments

In the same cluster terminal, check the queue and inspect the saved outputs:

```bash
squeue -u "$USER"
"$PICK_VENV/bin/python" cluster/inspect_followups.py \
  --controlled "$PICK_DIAG_OUTPUT" --dpo "$PICK_DPO_OUTPUT"
```

The [follow-up inspector](../cluster/inspect_followups.py) reads local records
without loading models. It reports run status, initial/latest fixed-case
metrics, clipping and component gradients, and the matched DPO gain interval
and paired source comparison. If inspecting the optional shorter DPO run, set
`PICK_DPO_OUTPUT` to that run's directory first.

Read the completion status and JSON reports, then examine the training logs
and saved evaluation records. A controlled report with
`status: complete_with_warnings` needs its replay warnings reviewed before
interpretation; a successful scheduler exit alone does not resolve them. Keep
failed or incomplete runs separate from completed comparisons. For the fixed-case diagnostics, compare each method's
initial and final values on the exact fixed cases. For DPO, compare paired
prompt-level gains and uncertainty under the shared evaluation protocol, not
only the training loss.

The 50 evaluation prompts have already been reused during development. Do not
tune on them and describe them as an untouched test set. Choose the next
settings from the small training diagnostics, then use a separate final test
set and, when feasible, multiple training seeds for a stronger conclusion.
