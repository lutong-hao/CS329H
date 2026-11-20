# CS329H: comparison-based PickScore distillation

Run one command to **load cached image comparisons → build a 64-direction
PickScore space → train SD1.5 → evaluate and save statistics**.

The default uses existing SDXL-family images from Pick-a-Pic. **It does not load
SDXL weights or generate fresh SDXL images.** It generates SD1.5 images during
training and evaluation. Gradients flow through only the final **eight denoising
steps**, updating UNet LoRA adapters; the base model and PickScore stay frozen.

## Run on a GPU

Use a Python 3.10+ environment with a working CUDA PyTorch 2.7+ installation and
its matching torchvision build. A 24 GB NVIDIA GPU is the intended target for
the default 256px SD1.5 configuration; the new complete workflow still needs
an end-to-end GPU validation on your hardware.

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

The earlier small GPU test verified the core distillation path. CPU checks cover
comparison selection, held-out separation, rank-64 geometry, and statistics.
The newly connected full workflow has not yet been validated end to end on a GPU.
