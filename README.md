# CS329H: comparison-based PickScore distillation

**Reviewing the completed runs? Start with the [results review guide](docs/RESULTS_REVIEW.md)**
for the experiment table, plots, code pointers, known limitations, and runnable
CPU analyses. The [artifact index](results/training-artifacts/README.md) lists
what is included and what still needs collection.

For the current 1,000-prompt comparison of preservation weights 0.01/0.005 and
Diffusion DPO, start with the [public-data debugging handoff](docs/PUBLIC_1K_RESULTS.md).
It separates completed evaluations from ongoing training, explains the remaining
clipping concern, and links the compact evidence bundle. The pilot defaults
described below differ from this campaign's full ten-step FP32 configuration.
The [completed DPO evaluation and inspection package](results/dpo-final-2026-12-03/README.md)
contains the final matched comparison, training records, learning-signal audit,
and read-only diagnostic instructions.
For the image dataset, geometry caches, checksum verification, and collaborator reuse,
see the [data-sharing guide](docs/SHARING_EXPERIMENT_DATA.md).

The [512px OT preset](distillation/configs/public1k64-inputs-512-ddim20-last4-dev200.json)
uses 20 DDIM steps. The SD1.5 base generates steps 1–16 and LoRA is active
on steps 17–20 in training and inference. Each OT update covers four prompts
for 250 updates. The [campaign launcher](cluster/public1k512.py) defaults to
the prepared 5,000-prompt Pick-a-Pic pool under `PICK_OUTPUT_ROOT`.
Use `cluster/public1k512.sh submit --inputs-only` to generate the frozen SD1.5
reference bank first. Each image is saved at
`inputs/geometry-anchors/original-png/{prompt_id:06d}/{sample_index:04d}.png`
under the campaign directory. The corresponding compact records retain seeds,
PNG checksums, and features computed from the original floating-point image.
A later full submission reuses the recorded preparation jobs.
The shorter 512px run uses `PICK_512_PROFILE=16-images-10-steps` and a separate
`PICK_512_ROOT`. It keeps 16 images per model per prompt, uses ten DDIM steps,
and enables LoRA on steps 9 and 10. Up to three GPUs share the frozen reference
generation. One OT arm with preservation weight 0.01 trains for 250 updates.
Each 50-update checkpoint is evaluated on 200 held-out prompts with four seeds.
Preparation keeps the original splits, selects 1,000 training and 200 development
prompts, and prioritizes prompts with 32 distinct cached SDXL-family images
whose shorter edge is at least 512 pixels. Ties follow the original prompt-hash
order. For a selected bank of `m` images, OT uses `m` SD1.5 samples, and the
64 geometry anchors give half the weight to each model. Development uses four
paired seeds per prompt. The campaign saves and evaluates checkpoints at updates
50, 100, 150, 200, and 250. Update 10 is also saved for the benchmark restart.
Each evaluation can run while the next training segment proceeds. The campaign's
`inspect` command shows held-out PickScore gain, squared feature drift inside and
outside the reward subspace, total squared feature drift, and paired pixel MSE
against the original SD1.5 model. Each metric includes a prompt-bootstrap 95%
interval. Each training arm's `trajectory.json` updates when its evaluation finishes.
See `inputs/resolution-preparation.json` in the campaign
output for the verified image-count histogram.

For compute-cluster setup and reuse of existing SDXL images, see the separate
[cluster setup guide](docs/CLUSTER_SETUP.md).
For the fixed-training diagnostic and matched DPO baseline, see
[next experiment instructions](docs/NEXT_EXPERIMENTS.md).
For gradient checks, two/four-image controls, and balanced geometry, see the
[diagnostic plan](docs/DIAGNOSTIC_PLAN.md).
For 10,000 public pairs, the 8/10-step gradient controls, and matching-only versus
preservation-0.001 training, see the [current 10k run guide](docs/PUBLIC_10K_NEXT.md).
For 5,000 prompts with 64 balanced geometry anchors and up to 32 images per
side of OT, see the [5k experiment guide](docs/PUBLIC_5K_64_ANCHORS.md).
For preservation weights 0.01/0.005 and a Diffusion DPO baseline using the same
images and common 256px teacher inputs, see the [5k comparison guide](docs/PUBLIC_5K_DPO_COMPARISON.md).

Run one command to **load cached image comparisons → build a 64-direction
PickScore space → train SD1.5 → evaluate and save statistics**.

The default uses existing SDXL-family images from Pick-a-Pic. **It does not load
SDXL weights or generate fresh SDXL images.** It generates SD1.5 images during
training and evaluation. Gradients flow through only the final **eight denoising
steps**, updating UNet LoRA adapters; the base model and PickScore stay frozen.

## Run on a GPU

Use a Python 3.10+ environment with a working CUDA PyTorch 2.7+ installation and
its matching torchvision build. A 24 GB NVIDIA GPU is the intended target for
the default 256px SD1.5 configuration. The staged workflow has completed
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
The default preset explicitly sets learning rate `1e-5`, preservation weight
`0.01`, and gradient clipping at `1.0`. Historical runs keep their saved settings.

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
fit matrix supports both, with 95% prompt-bootstrap intervals. The default
training rank is 64 and can be changed explicitly in the preset. The LoRA
adapter rank is a separate parameter (8 by default).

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

The default retains **teacher-only cached-comparison geometry**. H_c has at most
rank two with two cached images; it is a local metric inside the global 64D space.
The new `comparison64-balanced2.json` and `comparison64-balanced4.json` presets
use balanced teacher/original-student anchors (2+2 or 4+4 per prompt) with a
separate four-image teacher target bank. These new GPU paths still need cluster
validation. More anchors do not guarantee a higher effective rank or reward gain.

The default student uses 10 deterministic DDIM steps, 256px images, and CFG 7.5.
Edit `distillation/configs/comparison64.json` for resolution, sampling, optimizer,
regularization, or checkpoint settings. Rank and gradient cutoff come from the
preset. The launcher pins model revisions and prints/saves the resolved config.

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

### Review and collect existing runs

See the [results review guide](docs/RESULTS_REVIEW.md) for the experiment table,
plots, implementation pointers, and runnable analyses. The
[artifact index](results/training-artifacts/README.md) identifies available,
derived, redacted, and missing records. Personal machine and cluster details are
removed from public copies; original downloads remain in the private archive.

Operational setup, job submission, and artifact collection are documented in the
separate [cluster setup guide](docs/CLUSTER_SETUP.md). Account names, hostnames,
and storage paths are supplied privately through environment variables.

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
