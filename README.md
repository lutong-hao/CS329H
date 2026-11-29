# CS329H: comparison-based PickScore distillation

For the Stanford cluster, including **reuse of the SDXL images from the completed
SFT pilot**, follow [the staged cluster workflow](#stanford-cluster-reuse-the-existing-sdxl-images).
It prepares a separate environment and lets you inspect the subspace before training.

Run one command to **load cached image comparisons → build a 64-direction
PickScore space → train SD1.5 → evaluate and save statistics**.

The default uses existing SDXL-family images from Pick-a-Pic. **It does not load
SDXL weights or generate fresh SDXL images.** It generates SD1.5 images during
training and evaluation. Gradients flow through only the final **eight denoising
steps**, updating UNet LoRA adapters; the base model and PickScore stay frozen.

## Run on a GPU

Use a Python 3.10+ environment with a working CUDA PyTorch 2.7+ installation and
its matching torchvision build. A 24 GB NVIDIA GPU is the intended target for
the default 256px SD1.5 configuration. The staged Stanford workflow has completed
100- and 1,000-update GPU runs using the existing generated SDXL images; their
downloaded reports are collected in [results/](results/training-artifacts/README.md). This validates
that execution path, not every dataset source or hardware configuration.

From this repository:

```bash
bash run_gpu.sh
```

Or open **[Run_GPU.ipynb](Run_GPU.ipynb)** in a GPU notebook environment and choose
**Run All**. The launcher installs Python dependencies and executes every stage.
It automatically downloads and caches eligible comparison images and the two
required model checkpoints. Dataset/model files are not bundled in Git.

If dependencies are already installed:

```bash
python -m distillation.experiment
```

The defaults are 512 training comparisons, 128 held-out comparisons, two images
per comparison, rank 64, 100 optimizer updates, and two generated evaluation
samples per held-out prompt. These are pilot settings, not a converged training
recipe. The launcher chooses bf16 when supported and fp16 otherwise.

Change the run size without editing Python:

```bash
bash run_gpu.sh --updates 500 --train-pairs 1024 --eval-pairs 128 \
  --output output/comparison64-long
```

Re-run the **same arguments** with `--resume` to reuse completed stages and resume
from the most recent training checkpoint. Changed settings require a new output
directory. Partial updates after the last checkpoint are archived before replay.
An interrupted evaluation is rerun with the same fixed seeds.

## Which models and data?

| Role | Default | What runs |
| --- | --- | --- |
| Frozen reward / image embedding | `yuvalkirstain/PickScore_v1` | Encodes cached and generated images; provides scalar reward gradients |
| Image/text preprocessing | `laion/CLIP-ViT-H-14-laion2B-s32B-b79K` processor | Preprocessing metadata and tokenizer; not a third model checkpoint |
| Student | `stable-diffusion-v1-5/stable-diffusion-v1-5` | Original and LoRA-adapted SD1.5 with identical sampling settings |
| Teacher targets | Cached Pick-a-Pic comparisons with **both** generator labels starting `stable-diffusion-xl` | Two cached image features per prompt; no SDXL execution |

The dataset source is the project's [Pick-a-Pic v2 mirror](https://huggingface.co/datasets/liuhuohuo2/pick-a-pic-v2),
revision `f602d48e244a68f04e9bcb6ca2a9ed5bcb578576`. Dataset streaming loads a seeded
subset without materializing the full dataset. Selection stops at the requested
counts, or fails if `--max-rows` (100,000 by default) is exhausted. Labels, model
versions, image hashes, and the selection protocol are recorded.

The cached images include older SDXL/beta versions. **This is distillation from
a dataset of SDXL-family images, not specifically SDXL 1.0.** The distribution
is also restricted to binary, non-tie comparisons where both images qualify.
The seeded streaming subset is not a uniform sample of every dataset prompt.

Already have the project's cached pair manifest and JPEGs? Avoid dataset downloads:

```bash
bash run_gpu.sh --manifest data/manifest.jsonl --images data/images
```

The local manifest format is one JSON object per line:

```json
{"prompt":"A red bicycle beside a brick wall","images":["hash_a","hash_b"],"generators":["stable-diffusion-xl-v2-2","stable-diffusion-xl-beta-v2-2-2"],"label":1,"uids":["uid_a","uid_b"]}
```

`label=1` means the first image won; `label=0` means the second image won. Images
are `<hash>.jpg` under `--images` (explicit filenames are also accepted). Selection
uses one comparison per normalized prompt, rejects duplicate UIDs and decoded
images, and keeps prompts/images disjoint between training and evaluation.

## What space is constructed from the comparisons?

For each image in each training comparison, take the gradient of **its scalar
PickScore** with respect to the 1,280-dimensional post-layernorm CLS embedding
`f`, before learned projection and normalization:

```text
r(f,c) = exp(logit_scale) · <normalize(W f), normalized_text(c)>
g      = ∂r(f,c) / ∂f
H      = mean(g gᵀ) over both images of each training comparison
U      = the leading 64 eigenvectors of H
```

The gradients are raw and uncentered. PickScore uses float32; H and its
eigendecomposition use float64. Cached and generated images share the same
differentiable tensor preprocessing. If numerical rank is below 64, the run
fails rather than silently reducing the dimension.

**Preference labels do not weight these gradients.** They are retained to
report frozen PickScore's agreement with human comparisons. This follows the
scalar-score-gradient definition; it is not a winner-versus-loser loss gradient.
Both cached images are equally weighted teacher targets, including the loser.

Only training comparisons fit U. Held-out comparisons measure captured gradient
energy in that fixed space. The report compares 64 and 128 directions when the
fit matrix supports both, with 95% prompt-bootstrap intervals. Training itself
always uses 64. The LoRA adapter rank is a separate parameter (8 by default).

## What happens immediately after geometry?

The launcher writes a training-compatible `geometry.pt` and starts the optimizer
without another command. For each training prompt:

1. Generate adapted and original SD1.5 samples with matched noise and conditioning.
2. Match adapted features to the two cached teacher features using debiased
   Sinkhorn divergence. The cost is `(z-z')ᵀ H_c (z-z') / 64`, where `z=Uᵀf` and
   `H_c` is the projected gradient second moment for that comparison.
3. Penalize feature changes outside U relative to the original student.
4. Differentiate the whole multi-image objective in feature space, then replay
   individual student samples through the final eight denoising steps to
   accumulate LoRA gradients. The optimizer steps after all replay contributions.

This uses **teacher-only cached-comparison geometry**, rather than the earlier
balanced generated-teacher/original-student anchor population. H_c has at most
rank two with two cached images; it is a local metric inside the global 64D space.

The default student uses 10 deterministic DDIM steps, 256px images, and CFG 7.5.
Edit `distillation/configs/comparison64.json` for resolution, sampling, optimizer,
regularization, or checkpoint settings. The launcher fixes subspace rank to 64
and gradient steps to 8. It pins model revisions and saves the resolved config.

### Mathematical scope of the pilot

The implemented objective is a selective distillation surrogate:

```text
L = Sinkhorn_epsilon(T_c f_student, T_c f_teacher)
    + lambda * mean ||(I - U U^T)(f_student - f_original)||^2
T_c f = sqrt(2/k) * H_c^(1/2) * U^T f,  k = 64
```

The factor `sqrt(2/k)` compensates for GeomLoss's ground cost of half the
squared Euclidean distance, giving the intended quadratic cost divided by k.
The teacher targets are equally weighted. PickScore determines the geometry
and is measured during evaluation; there is no direct reward-maximization term.

For the empirical matrix `H = mean(g g^T)`, its leading k eigenvectors maximize
`trace(U^T H U) = mean ||U^T g||^2` among all orthonormal k-column matrices U.
Thus the reported captured energy has an exact empirical interpretation. It
does not prove an intrinsic reward dimension or capture on student images.
The local quadratic interpretation uses a first-order Taylor approximation
of reward and does not guarantee correctness for large feature displacements.

There is an important nullspace: two teacher gradients give each prompt's
`H_c` rank at most two. Matching therefore observes at most two linear
combinations inside the global 64-dimensional space; preservation acts only
outside that space. At least 62 in-subspace directions receive no direct
penalty for that prompt. Shared model parameters and other prompts can still
couple these directions. The Sinkhorn term compares transformed distributions,
and is not a distance that distinguishes all original feature distributions.

Feature-gradient replay applies the chain rule to the coupled multi-image loss
before summing per-image parameter gradients. Its correctness requires the
replayed features to match the first pass at unchanged parameters and random
inputs. The sampler deliberately detaches the prefix before the last eight
steps: these are truncated-backpropagation gradients, not full gradients
through all ten denoising steps. GPU replay consistency must be checked on
the actual models and precision.

The two scalar loss terms have different normalization, so their magnitudes
do not establish their relative influence on parameter updates. Complementary
feature preservation also does not guarantee preservation of every human-valued
image attribute. These limitations allow a mathematically coherent objective
to produce no reward improvement in a short run; effectiveness remains an
empirical question.

Background: [active subspaces](https://arxiv.org/abs/1408.0545),
[Sinkhorn divergences](https://proceedings.mlr.press/v89/feydy19a.html),
and [GeomLoss ground-cost conventions](https://www.kernel-operations.io/geomloss/api/pytorch-api.html).

## Statistics and outputs

Everything is written under `output/comparison64/` by default:

| Artifact | Contents |
| --- | --- |
| `summary.md`, `summary.json` | Run outcome, geometry, training totals, held-out metrics and intervals |
| `metrics.png`, `metrics.pdf` | Cumulative energy, objective curves, training reward gains |
| `geometry-report.json` | Eigenvalues, numerical rank, trace, energy captured, 64/128 comparison, human-label agreement |
| `geometry.pt`, `comparison-features.pt` | H, U, per-prompt H_c/square roots, raw gradients, features and scores |
| `train.jsonl`, `training.csv` | Loss, OT term, preservation term, reward scores/gain, projected drift, gradient norm, learning rate, prompt IDs, seconds/update and peak CUDA allocation |
| `evaluation.jsonl`, `evaluation-report.json` | Matched-seed original/adapted scores, reward win fraction, target OT change, projected/complement drift, pixel MSE, and paired prompt-bootstrap intervals |
| `checkpoint-*` | Diffusers LoRA weights and resumable optimizer/RNG/config state |
| `preview/` | Original/adapted samples for four held-out prompts |
| `data/`, `resolved-config.json`, `environment.json` | Image/manifest hashes, generator labels, selection provenance, model revisions, software and hardware |
| `status.json`, `stages.jsonl`, `*.log` | Completion/failure, stage timing, logs and errors |

Held-out prompts are excluded from both geometry fitting and optimizer updates.
Original and adapted evaluation samples use identical initial noise. Confidence
intervals resample prompts and condition on this fitted basis/trained adapter.
PickScore win fraction is an automatic reward metric, not human preference or an
independent quality evaluation. No FID or human-evaluation claim is made.

### Collect and publish existing runs

The [training evidence bundle](results/training-artifacts/README.md) contains
compact original reports, training/evaluation records, diagnostics, and previews.
Each collection has a manifest with file hashes and missing-artifact entries.
Convenience summaries, CSV exports, and plots reconstructed from downloaded
records are explicitly marked as derived. This bundle is currently partial.

To download remaining artifacts, run this in a **local Mac terminal**, where SSH
can prompt for Stanford authentication:

```bash
cd /Users/lthao/Desktop/CS329H/project/teammate-code
python3 cluster/collect_training_artifacts.py --checkpoint-mode final
```

The collector reads `generated-*` runs from
`lhao@scdt.stanford.edu:/soalnas/share/data/lhao/cs329h-pickscore/output` and saves
them to local `output/`, which Git ignores. It downloads all regular run files
except intermediate checkpoints, checks available disk space, and records a
transfer inventory under `output/.collection/`. Use `--checkpoint-mode all` for
every checkpoint or `--inventory-only` to inspect sizes first. Symlinks are
recorded without following them; missing or inaccessible artifacts yield a
partial collection report. Referenced images outside the run directories are
not included automatically. The cluster files are never changed.

After collection, create a fresh compact bundle with a Python environment that
has matplotlib installed:

```bash
python scripts/package_training_artifacts.py --project-root .. \
  --output results/training-artifacts-refreshed
```

Review its manifests before committing. Tensor banks, full datasets, and model
checkpoints stay in the local archive; the Git bundle contains compact evidence.
The packager refuses to overwrite an existing bundle.

## Other entry points

The earlier workflows remain available:

- `python -m distillation.cached_spectrum ...`: standalone single-image dataset spectrum analysis.
- `python -m distillation.spectrum ...`: generated teacher/student spectrum study.
- `python -m distillation.run all --config distillation/configs/pickscore_sdxl_sd15.json`:
  explicitly generates fresh SDXL 1.0 targets and original-student anchors, then
  builds balanced geometry and trains. This is separate from the default cached-comparison launcher.
- `python -m distillation.run all --config distillation/configs/smoke.json`:
  the earlier two-update wiring check (rank 4 because it has only eight anchors).
- `python -m distillation.sample --checkpoint PATH --prompt "Your prompt"`:
  load an exported adapter and generate an original/adapted preview.

CPU checks cover comparison selection, held-out separation, rank-64 geometry,
statistics, training retries, and checkpoint reload. The staged generated-image
workflow has also completed preparation, geometry, training, and held-out GPU
evaluation. The 1,000-update run's mean PickScore gain was +0.0283, with a 95%
prompt-bootstrap interval of [-0.0277, 0.0858]; this is not evidence of a reliable
quality improvement. The [results index](results/training-artifacts/README.md) distinguishes original
downloads, derived summaries, and artifacts still missing from the local archive.

## Stanford cluster: reuse the existing SDXL images

The scripts in `cluster/` default to reusing these completed experiment directories:

- `/soalnas/share/data/lhao/cs329h/runs/pilot/teacher_train`: 500 training prompts, four SDXL images each.
- `/soalnas/share/data/lhao/cs329h/runs/pilot/teacher_validation`: 50 validation prompts, four images each.

These paths/counts come from the existing experiment records; confirm the files
remain on the cluster. The importer reads `run.json`, `metadata.jsonl`, and PNGs.
It validates the recorded image hashes and preserves the original split. The
validation prompts become this pilot's held-out development prompts, not a new
untouched test benchmark. The original test split remains unused.

For this two-image implementation, it selects sample indices **0 and 1** per prompt,
without ranking or filtering by reward. Samples 2 and 3 remain available for later
experiments. No teacher generation or SDXL weight download is needed. The new
work is extracting frozen PickScore features/gradients, fitting geometry, and
training/evaluating SD1.5. Generated images have no human preference labels:
the manifest records `label: null`, and human-label accuracy is reported as null.

The new environment, cache and outputs live under
`/soalnas/share/data/lhao/cs329h-pickscore`. The previous SFT environment is separate.
The default geometry uses teacher images only, not the older balanced mixture
of teacher and original-student anchors. This is a development pilot at 256px
and 10 DDIM steps; align data and sampling settings before comparing final
results to the earlier 512px/30-step SFT baseline.

### 1. Copy this updated checkout from your Mac

Use the local checkout so the new cluster/import code is included. These commands
copy files without deleting remote results. They do not publish your branch to GitHub.

```bash
ssh lhao@scdt.stanford.edu 'mkdir -p /soalnas/share/data/lhao/cs329h-pickscore'
rsync -av --exclude '.git/' --exclude '.venv/' --exclude '__pycache__/' \
  --exclude 'output/' --exclude 'data/' --exclude 'cache/' --exclude 'logs/' \
  /Users/lthao/Desktop/CS329H/project/teammate-code/ \
  lhao@scdt.stanford.edu:/soalnas/share/data/lhao/cs329h-pickscore/
```

### 2. Log into the submission host and check the previous images

```bash
ssh -J lhao@scdt.stanford.edu lhao@sc.stanford.edu
cd /soalnas/share/data/lhao/cs329h-pickscore
mkdir -p logs
ls ../cs329h/runs/pilot/teacher_{train,validation}/{run.json,metadata.jsonl}
```

If these files are absent, locate or restore the original generation directories
before proceeding. Set `PICK_TEACHER_TRAIN` and `PICK_TEACHER_VALIDATION` to their
actual locations if needed. Do not replace training images with validation images.

Use Slurm for environment installation, image processing and GPU work. Stanford
[SC guidance](https://cluster.cs.stanford.edu/) requires environment construction
on group compute nodes; [the usage policy](https://cluster.cs.stanford.edu/sc/policy/)
reserves the login/transfer hosts for their designated light tasks. The supplied
setup and preparation jobs use CPU allocations. Preparation downloads model
files with one worker; it also hashes/decodes the source images. It needs outbound
Hugging Face access from that allocation. GPU stages run with downloads disabled.

### 3. Submit setup, preparation and the small GPU test

Run this block on `sc` from the new project directory:

```bash
setup_id=$(sbatch --parsable cluster/setup.sbatch) &&
prep_id=$(sbatch --parsable --dependency="afterok:${setup_id%%;*}" cluster/prepare.sbatch smoke) &&
smoke_id=$(sbatch --parsable --dependency="afterok:${prep_id%%;*}" \
  cluster/gpu.sbatch smoke) &&
printf 'Setup: %s\nPreparation: %s\nGPU smoke: %s\n' "$setup_id" "$prep_id" "$smoke_id"
squeue -u lhao
```

Dependencies ensure each job starts only after the preceding job succeeds.
The submission chain stops if Slurm rejects a submission. The GPU job keeps its
12-hour limit for this first end-to-end validation; this is an allowance, not an
estimate of how long the small run will take.
Setup reads the existing managed Python path if available, then builds a new
environment. It uses the [official matching PyTorch 2.8.0/torchvision 0.23.0 CUDA
12.6 wheels](https://pytorch.org/get-started/previous-versions/#v280), installs
the remaining dependencies, and runs CPU tests. If the existing interpreter is
unavailable, `PICK_PYTHON` can select another Linux Python 3.10+ installation.

The small run uses **64 training prompts, 8 validation prompts, two optimizer
updates**, and two generated evaluation images per prompt. It tests the actual
new workflow, including checkpoint reload. It is not a quality experiment.

```bash
tail -F "logs/pickscore-gpu-${smoke_id%%;*}.out"
```

The log appears when the job starts. Ctrl+C stops following the log, not the job.
After completion, check both the scheduler and saved experiment status:

```bash
sacct -j "${setup_id%%;*},${prep_id%%;*},${smoke_id%%;*}" \
  --format=JobID,JobName,State,ExitCode,Elapsed
.venv/bin/python cluster/inspect_run.py output/generated-smoke
```

Continue only when the jobs completed successfully and the report says
`status: complete`, two optimizer updates, and eight held-out prompts. Losses and
gradient norms must be finite; check that gradients are nonzero and adapted
outputs can change. A positive reward gain is not required after only two updates.
If a job fails, inspect `logs/pickscore-setup-JOBID.out`,
`logs/pickscore-prepare-JOBID.out`, or `logs/pickscore-gpu-JOBID.out`.

The setup job allows six hours; the original two-hour setting proved insufficient
for job 18614473. A Slurm time limit ends the job even if installation is still
working. Check the last setup log lines before retrying: a longer allocation does
not fix a blocked filesystem or broken installation. The updated bootstrap logs
each phase with a timestamp and verifies framework imports as well as package
metadata. On a retry, it reuses the package cache and the existing environment.
If imports fail or pip reports a corrupt package, diagnose/repair that package or
use a separate fresh environment instead of assuming the partial install is valid.
Dependent `afterok` jobs will not proceed after a timeout. Cancel the obsolete
pending preparation/smoke jobs and submit a fresh chain linked to the new setup
job; do not leave them attached to the failed job ID.

If evaluation fails after saving a checkpoint with the error `When using the
offline mode, you must specify a weight_name`, update `distillation/experiment.py`
and `distillation/sample.py` from this checkout. Both now explicitly load the
local `pytorch_lora_weights.safetensors` file. Resubmit `sbatch cluster/gpu.sbatch
smoke` with the same output and settings: completed geometry and training stages
are skipped, and evaluation/reporting are retried using the saved checkpoint.

### 4. Fit the larger subspace, then stop

After the small run succeeds, prepare the full existing image set and fit geometry:

```bash
pilot_prep_id=$(sbatch --parsable cluster/prepare.sbatch pilot)
geometry_id=$(sbatch --parsable --dependency="afterok:${pilot_prep_id%%;*}" \
  --time=02:00:00 cluster/gpu.sbatch geometry)
```

This uses **500 training prompts and 50 validation prompts**, with two existing
SDXL images per prompt. It does not train the pilot adapter yet. After success:

```bash
.venv/bin/python cluster/inspect_run.py output/generated-pilot
```

Expect `status: ready_for_training`, rank 64, feature dimension 1280, 1,000
training-image gradients, and numerical rank at least 64. The saved basis is
`output/generated-pilot/geometry.pt`.

Review `heldout_retained_energy`, the 64/128 capture fractions and intervals in
`rank_comparison`, and `extra_128_over_64`. These measure how much reward-gradient
energy the training-fitted directions capture on different prompts. Rank 64 is
a configured hypothesis. No universal capture percentage establishes a useful
subspace, and fitting a basis does not establish improved image quality.
If fewer than 128 nonzero directions are available, `rank_comparison` is null;
the rank-64 held-out retention is still reported.

### 5. Start actual pilot distillation after reviewing geometry

```bash
train_id=$(sbatch --parsable cluster/gpu.sbatch train)
tail -F "logs/pickscore-gpu-${train_id%%;*}.out"
```

This reuses the prepared images and saved geometry, performs 100 optimizer
updates, then evaluates original/adapted SD1.5 with matched seeds. It writes
checkpoints, preview images, `summary.md`, `summary.json`, `metrics.png`, and
`evaluation-report.json` in `output/generated-pilot/`.

The FP16 training loop retries an overflowing backward pass with a reduced loss
scale, preserving the same prompt, teacher selection and random inputs. It allows
up to ten retries per optimizer update and records them separately in
`amp-retries.jsonl`; failed attempts are not counted as completed training updates.
Finite gradients still undergo strict norm clipping. Non-finite losses, feature
gradients, replay objectives, or persistent invalid parameter gradients stop the
run for diagnosis. Loss-scale recovery does not establish that the optimization
itself is stable or improving image quality.

If an older version stopped at `clip_grad_norm_` with a non-finite norm, transfer
the updated `distillation/train.py` and `distillation/precision.py`, then resubmit
the same training command. Geometry is reused. Checkpoints are saved every 25
updates: a failure before the first checkpoint requires restarting training from
update 1. The runner preserves the interrupted training log under a timestamped
filename before restarting; it cannot reconstruct optimizer state from log rows.

```bash
sacct -j "${train_id%%;*}" --format=JobID,JobName,State,ExitCode,Elapsed
.venv/bin/python cluster/inspect_run.py output/generated-pilot
```

### 6. Bring reports back to your Mac

In a **local Mac terminal**:

```bash
mkdir -p /Users/lthao/Desktop/CS329H/project/teammate-code/output/generated-pilot
rsync -av --include '*/' --include '*.json' --include '*.jsonl' --include '*.md' \
  --include '*.csv' --include '*.png' --include '*.pdf' --exclude '*' \
  lhao@scdt.stanford.edu:/soalnas/share/data/lhao/cs329h-pickscore/output/generated-pilot/ \
  /Users/lthao/Desktop/CS329H/project/teammate-code/output/generated-pilot/
```

This copies reports/previews; checkpoints and `geometry.pt` remain on the cluster.

### Inspect training before increasing the run size

The existing `metrics.png` plots the training losses and reward gain. For separate
loss scales, rolling averages, clipping, retries and actual prompt coverage, run
this lightweight diagnostic on the cluster after copying the updated script:

```bash
cd /soalnas/share/data/lhao/cs329h-pickscore
.venv/bin/python cluster/diagnose_training.py output/generated-pilot
```

It reads saved JSON/JSONL only, needs no GPU, and creates
`diagnostics/training-diagnostics.json` and `diagnostics/training-curves.png`.
Use `--window 10` to set the rolling window, or `--no-plot` for a standard-library
JSON report. It leaves training data, settings and checkpoints unchanged.

Copy just the diagnostic script from a **Mac terminal**:

```bash
rsync -av /Users/lthao/Desktop/CS329H/project/teammate-code/cluster/diagnose_training.py \
  lhao@scdt.stanford.edu:/soalnas/share/data/lhao/cs329h-pickscore/cluster/
```

After running it on the cluster, retrieve the reports from a **Mac terminal**:

```bash
mkdir -p /Users/lthao/Desktop/CS329H/project/teammate-code/output/generated-pilot/diagnostics
rsync -av \
  lhao@scdt.stanford.edu:/soalnas/share/data/lhao/cs329h-pickscore/output/generated-pilot/diagnostics/ \
  /Users/lthao/Desktop/CS329H/project/teammate-code/output/generated-pilot/diagnostics/
```

Interpret the curves together:

- Inspect transport on its own axis; lower means better teacher matching under
  this metric. Inspect weighted preservation on a separate axis. A growing
  preservation penalty without improving matching or reward warrants diagnosis.
- The objective is `transport + preservation_weight * preservation`. Transport
  is normalized by rank (64), whereas preservation sums squared drift over
  1,216 complementary dimensions. Equal loss values are not a target. Separate
  parameter-gradient measurements on fixed training examples are needed to
  establish which term controls updates; the existing logs contain only their
  combined gradient norm.
- Logged gradient norms are before clipping. Frequent clipping or AMP retries
  is a diagnostic signal, not proof of divergence. Retry rows can include older
  interrupted attempts and do not count as successful optimizer updates.
- Different updates use different prompts/noise. Rolling averages and first/last
  windows are descriptive, not paired evaluations or confidence intervals.
  Judge improvement using matched held-out comparisons and image previews.
- Count actual distinct `prompt_ids` before adding prompts. With one uniformly
  sampled prompt per update, 100 updates encounter about 91 of 500 prompts in
  expectation; the report measures the actual count.

A useful next experiment is a fresh 100-update run with learning rate `1e-5`
instead of `1e-4`, after checking replay consistency and the two loss-gradient
magnitudes. Keep data, subspace, sampling and preservation weight fixed. This is
a hypothesis to test, not a known fix. If stable curves and validation support
further training, compare 500–1,000 updates before collecting more prompts.

"More samples" can mean different changes:

| Change | What it tests | Current support |
| --- | --- | --- |
| Student images per prompt: 2 to 4 | A less sparse empirical student distribution for OT | `student_batch` in a fresh config; more generation/replay work |
| Sampled prompts per update: 1 to 4 | Averaging gradients across more prompt draws | `accumulation_steps`; about four times the work per update |
| Teacher images per prompt: 2 to 4 | More existing SDXL targets per prompt | Requires generalizing the pair-specific importer and geometry pipeline; a config edit alone is insufficient |
| Evaluation images per prompt: 2 to 4 or 8 | More thorough measurement of a fixed adapter | Separate evaluation output; does not improve training or add independent prompts |

Change one factor at a time and compare compute/sample budgets as well as update
counts. Existing samples 2 and 3 can supply additional teacher images once the
pipeline supports them. New SDXL generation is not the first requirement.
Keep the existing 50 validation prompts for development and reserve untouched
test prompts for final assessment.

Changed settings require a fresh run configuration and output directory. The
cluster wrapper currently fixes the pilot to 100 updates and two evaluation
samples; changing `PICK_OUTPUT_ROOT` alone does not alter those settings. Simply
resubmitting a completed pilot with `--resume` skips its completed stages and
does not extend training.

### Run the fixed-prompt probe and lower-learning-rate comparison

The probe makes no optimizer updates. It checks four seeded training prompts
at zero-initialized LoRA and the saved pilot checkpoint, using the same noise
and teacher targets in both phases. Its report includes original/zero-adapter
agreement, first-pass/replay agreement, separate matching/preservation feature
and parameter gradient norms, their parameter-gradient cosine, and the local
metric eigenvalues. It restores the exact float32 training adapter and verifies
the checkpoint's geometry hash and configuration.

From a **Mac terminal**, transfer the new files:

```bash
rsync -av /Users/lthao/Desktop/CS329H/project/teammate-code/distillation/probe.py \
  lhao@scdt.stanford.edu:/soalnas/share/data/lhao/cs329h-pickscore/distillation/
rsync -av /Users/lthao/Desktop/CS329H/project/teammate-code/cluster/{fork_training.py,probe.sbatch,variant_prepare.sbatch,variant.sbatch} \
  lhao@scdt.stanford.edu:/soalnas/share/data/lhao/cs329h-pickscore/cluster/
```

Then, in the **cluster terminal**:

```bash
cd /soalnas/share/data/lhao/cs329h-pickscore
mkdir -p logs
pick_prepare_id=$(sbatch --parsable cluster/variant_prepare.sbatch) &&
pick_probe_id=$(sbatch --parsable cluster/probe.sbatch) &&
pick_variant_id=$(sbatch --parsable \
  --dependency="afterok:${pick_prepare_id%%;*}:${pick_probe_id%%;*}" --kill-on-invalid-dep=yes \
  cluster/variant.sbatch \
  /soalnas/share/data/lhao/cs329h-pickscore/output/generated-pilot-lr1e-5) &&
printf 'Prepare: %s\nProbe: %s\nLower-LR: %s\n' "$pick_prepare_id" "$pick_probe_id" "$pick_variant_id"
```

Run this submission block once. Preparation uses a CPU allocation to copy the
validated frozen data/geometry to a fresh directory, while the GPU probe can
run independently. It preserves model revisions, the original seed, data order, rank,
sampling settings, precision, loss weights and evaluation settings. Only the
learning rate changes in this 100-update comparison; paths/provenance describe
the new directory. No source adapter, optimizer or training logs are reused.
The GPU runner validates matching tensor banks, stays offline, and uses the
ordinary experiment stage/resume logic.

The probe wrapper enables `--strict-replay`: a warning or severe mismatch stops
the dependent training job. Tolerances are recorded in its report and are
engineering checks, not proof of numerical exactness. Any failed dependency
cancels the new training job rather than leaving it pending indefinitely.
An SSH disconnect does not stop submitted jobs. Preparation and the probe each
have a one-hour limit; training/evaluation has a four-hour limit. These are
limits, not runtime estimates. Training requires both preparation and the probe
to succeed.

Inspect manually while jobs run, without a polling loop:

```bash
squeue -u lhao
sacct -j "${pick_prepare_id%%;*},${pick_probe_id%%;*},${pick_variant_id%%;*}" \
  --format=JobID,JobName,State,ExitCode,Elapsed
```

The probe report is normally
`output/generated-pilot/diagnostics/probe-checkpoint-000100/report.json`.
Training writes its independent summary to
`output/generated-pilot-lr1e-5/summary.json`. After successful training:

```bash
.venv/bin/python cluster/inspect_run.py output/generated-pilot-lr1e-5
.venv/bin/python cluster/diagnose_training.py output/generated-pilot-lr1e-5
```

Retrieve both outputs with the report-transfer filters in step 6, using the
corresponding directory names. Review replay errors and component gradients
before interpreting the learning-rate comparison. Lower drift alone is not
success: assess paired held-out reward and teacher matching as well. Use the
validation set for these development decisions and leave the test split unused.

If a training job is interrupted, resubmit `cluster/variant.sbatch` with the
same absolute output path; do not rerun `create`, which refuses to overwrite
an existing directory. If preparation is forcibly terminated and leaves a
partial destination, choose a fresh destination for preparation and training.
The probe likewise refuses an existing report directory;
to investigate a failed probe, supply a new `--destination` when resubmitting it.
Do not submit another training job until the replay checks are understood.

### Test a smaller preservation weight

The reported `generated-pilot-lr1e-5` probe reproduced first-pass features
exactly on four fixed prompts at initialization and at update 100. At that
checkpoint, preservation/transport parameter-gradient norm ratios were about
476, 330, 47, and 75 with preservation weight 1. Two gradient cosines were
positive and two were negative: preservation does not oppose matching on
every prompt. These are four training examples, not a population estimate or
evidence of improved held-out quality.

A controlled next trial changes only `preservation_weight` from 1 to 0.01,
keeping learning rate 1e-5 and 100 updates. At the measured checkpoint this
would rescale those ratios to 4.76, 3.30, 0.47, and 0.75. It is a diagnostic
candidate, not a fitted optimum; ratios will change along a fresh trajectory.
The run reuses frozen geometry/data but starts a fresh adapter and optimizer
with the same initialization seed. It does not continue the old checkpoint.

The variant creator accepts `--preservation-weight`; omitting it retains the
source weight. The CPU preparation wrapper accepts the weight as an optional
third argument after the source and destination directories.

First transfer the two updated files from a **Mac terminal**:

```bash
rsync -av \
  /Users/lthao/Desktop/CS329H/project/teammate-code/cluster/fork_training.py \
  /Users/lthao/Desktop/CS329H/project/teammate-code/cluster/variant_prepare.sbatch \
  lhao@scdt.stanford.edu:/soalnas/share/data/lhao/cs329h-pickscore/cluster/
```

In the **cluster terminal**, submit this block once:

```bash
cd /soalnas/share/data/lhao/cs329h-pickscore
mkdir -p logs
pick_source=/soalnas/share/data/lhao/cs329h-pickscore/output/generated-pilot-lr1e-5
pick_output=/soalnas/share/data/lhao/cs329h-pickscore/output/generated-pilot-lr1e-5-pres1e-2

pick_prepare_id=$(sbatch --parsable cluster/variant_prepare.sbatch "$pick_source" "$pick_output" 0.01) &&
pick_train_id=$(sbatch --parsable \
  --dependency="afterok:${pick_prepare_id%%;*}" --kill-on-invalid-dep=yes \
  cluster/variant.sbatch "$pick_output") &&
pick_probe_id=$(sbatch --parsable \
  --dependency="afterok:${pick_train_id%%;*}" --kill-on-invalid-dep=yes \
  cluster/probe.sbatch --output "$pick_output") &&
printf 'Prepare: %s\nTrain: %s\nProbe: %s\n' "$pick_prepare_id" "$pick_train_id" "$pick_probe_id"
```

Preparation runs on a CPU node; training/evaluation and then the diagnostic
probe use GPU allocations. A failed prerequisite cancels its dependent job.
No new teacher images or model downloads are needed. As with the lower-LR
trial, creating an existing destination is refused; interrupted training can
resume using the same `cluster/variant.sbatch` command and output directory.

After training finishes, inspect the independent result:

```bash
.venv/bin/python cluster/inspect_run.py output/generated-pilot-lr1e-5-pres1e-2
.venv/bin/python cluster/diagnose_training.py output/generated-pilot-lr1e-5-pres1e-2
```

The subsequent probe writes
`output/generated-pilot-lr1e-5-pres1e-2/diagnostics/probe-checkpoint-000100/report.json`.
Compare held-out reward gain and transport improvement with the weight-1
baseline, together with **raw** preservation/inside-subspace drift and the
new probe's component gradients. Total losses under different preservation
weights are not directly comparable: a lower total can follow mechanically
from the changed weight. Keep the test split untouched while selecting settings.

### Run the selected settings for 1,000 updates

The completed 100-update weight-0.01 pilot reported held-out PickScore gain
0.0280 (95% interval -0.0136 to 0.0764), a 55% reward win fraction, and raw
preservation loss 8.14. Its four checkpoint probes had weighted
preservation/transport gradient ratios 1.40 to 2.42. The reward and transport
improvement intervals still include zero. A longer run tests duration while
keeping the other settings fixed; it is not a guarantee of better quality.

The preparation wrapper's optional fourth argument is the number of updates.
This experiment uses 1,000 total updates, learning rate 1e-5, and preservation
weight 0.01. Frozen data/geometry are copied from the completed 100-update
pilot, with a fresh adapter and optimizer and the same initialization seed.
Original results are retained in their separate directory.

Transfer the updated wrapper from the **Mac terminal**:

```bash
rsync -av \
  /Users/lthao/Desktop/CS329H/project/teammate-code/cluster/variant_prepare.sbatch \
  lhao@scdt.stanford.edu:/soalnas/share/data/lhao/cs329h-pickscore/cluster/
```

Then submit once in the **cluster terminal**:

```bash
cd /soalnas/share/data/lhao/cs329h-pickscore
mkdir -p logs
pick_source=/soalnas/share/data/lhao/cs329h-pickscore/output/generated-pilot-lr1e-5-pres1e-2
pick_output=/soalnas/share/data/lhao/cs329h-pickscore/output/generated-pilot-lr1e-5-pres1e-2-u1000

pick_prepare_id=$(sbatch --parsable cluster/variant_prepare.sbatch "$pick_source" "$pick_output" 0.01 1000) &&
pick_train_id=$(sbatch --parsable \
  --dependency="afterok:${pick_prepare_id%%;*}" --kill-on-invalid-dep=yes \
  cluster/variant.sbatch "$pick_output") &&
pick_probe_id=$(sbatch --parsable \
  --dependency="afterok:${pick_train_id%%;*}" --kill-on-invalid-dep=yes \
  cluster/probe.sbatch --output "$pick_output") &&
printf 'Prepare: %s\nTrain: %s\nProbe: %s\n' "$pick_prepare_id" "$pick_train_id" "$pick_probe_id"
```

At the previous measured 5.8 seconds/update, training alone is approximately
97 minutes; evaluation, checkpoint I/O, preparation, the final probe, and queue
time add to that. The training allocation retains its four-hour limit. A
timeout can resume the same variant from its saved state by resubmitting
`cluster/variant.sbatch` with the same absolute output directory. Any dependent
probe canceled after a failed training job must also be submitted again after
successful recovery.

Checkpoint frequency remains 25 updates, saving both step 500 and step 1,000.
The standard summary evaluates only the final checkpoint at step 1,000. A
500-versus-1,000 comparison requires a separate checkpoint-specific evaluation;
the presence of checkpoint 500 alone is not an intermediate validation result.
The final diagnostic probe uses checkpoint 1,000 and writes
`diagnostics/probe-checkpoint-001000/report.json` inside the new run.

With one uniform prompt draw per update from 500 training prompts, 1,000 draws
cover about 432 prompts in expectation (86.5%), not exactly two visits to each
prompt. Repeated prompts use new step-derived noise. The actual coverage is
reported by the diagnostics utility.

After training finishes:

```bash
.venv/bin/python cluster/inspect_run.py output/generated-pilot-lr1e-5-pres1e-2-u1000
.venv/bin/python cluster/diagnose_training.py output/generated-pilot-lr1e-5-pres1e-2-u1000
```

Compare held-out reward, teacher matching, and raw drift with the 100-update
pilot. These prompts serve as validation during development; retain the
untouched test split for final assessment. A second training seed would be
needed to start checking whether any apparent improvement is reproducible.

For the original smoke/pilot workflow, `cluster/prepare.sbatch` and
`cluster/gpu.sbatch` resume their existing settings after failure or timeout.
Change `PICK_OUTPUT_ROOT` to a fresh directory before changing those experiment
settings. Do not prepare smoke and pilot concurrently the first time, since
they share the generated-image import.

The previous Pick-a-Pic workflow remains available by exporting
`PICK_SOURCE=comparisons` before submission. It uses separate output folders
and 512/128 train/held-out pairs for the pilot. Neither workflow generates fresh
SDXL images. For one H200 instead of the configured A6000, use
`sbatch --gres=gpu:h200nvl:1 ...` if that resource is available to your account.
