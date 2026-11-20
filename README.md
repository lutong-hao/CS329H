# CS329H: PickScore geometry and selective diffusion distillation

Estimate the reward-sensitive directions of PickScore, compare the energy
captured by 64 and 128 directions, and distill SDXL into SD1.5 using a selective
optimal-transport objective. SD1.5 receives gradients through **only the final
eight denoising steps**. The trainable parameters are UNet LoRA adapters.

Two spectrum workflows are provided:

- **Cached dataset images:** compute PickScore gradients directly from existing
  SDXL-family images. No diffusion model or image generation is needed.
- **Generated anchors:** sample an equal mixture of SDXL and original SD1.5
  images for each prompt, matching the population used by the distillation code.

## Setup

Use Python 3.10+ and a CUDA GPU for model execution. Install a CUDA-compatible
PyTorch/torchvision pair for your machine, then install the remaining dependencies:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Run all commands from the repository root. Model weights are downloaded from
Hugging Face on first use. Set `HF_HOME` to choose a cache directory. CPU analysis
of saved gradients does not require a GPU. Images, weights, and run outputs are
not included in this repository.

## What is E[ggᵀ] here?

Let `f(x)` be PickScore's **1,280-dimensional post-layernorm CLS image embedding**,
before its learned visual projection and L2 normalization. With normalized text
embedding `t(c)`, the frozen reward head is

```text
r(f,c) = exp(logit_scale) · <normalize(W f), t(c)>
g      = ∂r(f,c) / ∂f
H      = (1/N) Σ_i g_i g_iᵀ
```

This is the uncentered second moment of raw scalar-score gradients. Gradients are
not normalized, centered, whitened, or taken with respect to model parameters.
PickScore runs in float32; second moments and eigendecompositions use float64.
The in-sample energy at rank `k` is `sum(eigenvalues[:k]) / trace(H)`.

For a less optimistic comparison, fit `U_k` using fit prompts and report
`sum(||U_kᵀ g||²) / sum(||g||²)` on disjoint held-out prompts. The reports include
95% prompt-bootstrap intervals and the paired gain from 64 to 128 directions.
These intervals condition on the fitted basis; they do not include uncertainty
from estimating that basis.

## Spectrum from cached SDXL-family images

The selector accepts the project's Pick-a-Pic pair manifest format:

```json
{"prompt":"A red bicycle beside a brick wall","images":["image_hash_a","image_hash_b"],"generators":["stable-diffusion-xl-v2-2","another-model"]}
```

Images must already exist as `<image_hash>.jpg` in your image directory. Select
2,048 distinct prompts, with one image per prompt and a 75%/25% fit/held-out split:

```bash
python -m distillation.cached_spectrum select \
  --manifest data/manifest.jsonl \
  --output data/sdxl-anchors.jsonl \
  --count 2048

python -m distillation.cached_spectrum extract \
  --manifest data/sdxl-anchors.jsonl \
  --images data/images \
  --output output/cached-sdxl-spectrum \
  --batch 8

python -m distillation.cached_spectrum analyze \
  --output output/cached-sdxl-spectrum

python -m distillation.plot_spectrum \
  --output output/cached-sdxl-spectrum
```

Selection uses the `stable-diffusion-xl` generator-label prefix, deduplicates
normalized prompts and image hashes, and does not select by preference label.
Use `--generator-prefix` to restrict the label. To use another dataset directly,
provide JSONL rows with `prompt`, `image` (relative to `--images`), a unique integer
`prompt_id`, `split` (`fit` or `heldout`), and optionally `generator`.

Outputs include `gradients.npy`, `H_all.npy`, `H_fit.npy`, `U_fit_128.npy`,
`spectrum-report.json`, model/processor revisions, selection provenance, and
`spectrum.png`/`spectrum.pdf`. Extraction requires a fresh output directory;
analysis refuses incomplete extraction. Reduce `--batch` if GPU memory is tight.

**Interpretation:** older SDXL/beta labels in Pick-a-Pic do not establish that
images came from the SDXL 1.0 checkpoint. This workflow estimates a dataset-based
teacher-only spectrum. It is not the balanced SDXL 1.0/original-SD1.5 geometry,
and its output is not directly accepted as a distillation training bank.

## Small distillation check

```bash
python -m distillation.run all --config distillation/configs/smoke.json

python -m distillation.sample \
  --checkpoint output/distillation/smoke/checkpoint-000002 \
  --prompt "A red bicycle beside a brick wall" \
  --output output/distillation/smoke/preview
```

The smoke configuration uses two prompts, two images per source per prompt,
10 DDIM steps, SDXL at 512px, SD1.5 at 256px, rank 4, and two optimizer updates.
It checks the pipeline at low cost; eight anchors cannot establish whether
64 or 128 directions are adequate.

## Distillation run

Edit `distillation/configs/pickscore_sdxl_sd15.json` and provide your prompt file
(one prompt per line, or JSONL rows containing `prompt`). The included prompts
are examples, not an evaluation dataset. Use immutable model revision hashes
in the configuration when reproducing a run.

```bash
python -m distillation.run all \
  --config distillation/configs/pickscore_sdxl_sd15.json
```

The stages can also run independently through `distillation.run`:
`cache-teacher`, `cache-original`, `geometry`, and `train`.

1. Cache SDXL targets and original-SD1.5 anchors under the recorded protocol.
2. Estimate `H` on equal teacher/student anchor counts per prompt and extract
   its leading `rank` eigenvectors `U`.
3. Estimate each prompt's projected second moment `H_c`. Match the adapted
   student and teacher distributions with debiased Sinkhorn divergence, using
   ground cost `(z-z')ᵀ H_c (z-z') / rank` for `z = Uᵀ f(x)`.
4. Penalize changes outside `U` relative to the original student with identical
   noise, scheduler, and conditioning.
5. Differentiate the complete multi-image objective in feature space, then
   replay each student sample separately to accumulate LoRA gradients. Detach
   at the boundary before the final eight denoising steps. PickScore and base
   diffusion weights remain frozen.

`geometry.pt` stores raw gradients, `H`, `U`, per-prompt projected matrices and
their square roots, features, scores, and protocol hashes. Training saves
`train.jsonl`, resumable optimizer state, and standard Diffusers LoRA weights.
Caches with mismatched protocols are rejected. Resume with:

```bash
python -m distillation.run train \
  --config distillation/configs/pickscore_sdxl_sd15.json \
  --resume output/distillation/pickscore/checkpoint-000100
```

Only the total update count and checkpoint interval may change on resume.

## Spectrum from generated teacher/student anchors

For the exact sampling distribution, set `prompts` in
`distillation/configs/spectrum.json` to a larger prompt file (for example, 256
distinct prompts). The supplied example prompt file is too small for a reliable
64-versus-128 comparison. This command only builds geometry; it does not train:

```bash
python -m distillation.spectrum run \
  --config distillation/configs/spectrum.json --minutes 45
python -m distillation.spectrum analyze --output output/distillation/spectrum
python -m distillation.plot_spectrum --output output/distillation/spectrum
```

The runner pins model revisions, saves completed 32-prompt batches, and keeps
all images for a prompt in one split. It stops within the configured workload
budget and labels partial results. Reports separate teacher, original-student,
and balanced held-out energy and include fit-set-size sensitivity checks.

## Status and limits

The core two-update distillation pipeline previously passed a small GPU check:
saved gradients reconstructed `H`, gradients reached LoRA parameters, adapter
weights changed, and the exported adapter loaded for image generation. The new
cached-image workflow and larger studies still need an end-to-end GPU run.
The full-resolution training configuration has not been validated by the small
check. A spectrum measures local reward sensitivity in these coordinates; it
does not establish preference accuracy or final distillation quality.

The implementation is self-contained under `distillation/`; `transport.py`
retains the project's existing selective Sinkhorn cost and preservation loss.
