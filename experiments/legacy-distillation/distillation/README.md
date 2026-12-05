# PickScore selective SDXL -> SD1.5 distillation

Implementation is written but **has not been executed or GPU-tested**. Start with
`colab_smoke.ipynb`. The small configuration is for checking wiring and memory,
not measuring quality. No model downloads, training, or tests were run when this
code was prepared.

This extends the existing project rather than replacing its experiments:

- `preference/pretrained_geometry.py`, `pickscore-pooled`: same feature coordinates
  and scalar PickScore reward, now usable on CUDA and differentiable image tensors.
- `synthetic/transport.py`: imported directly for the existing debiased Sinkhorn
  divergence and complementary-feature preservation, including exact cost scaling.
- The project proposal, equations (1) and (2): fixed balanced teacher/original
  anchors, global subspace, prompt-specific geometry, uniform sample weights.

## Method and gradient boundary

Let `f(x)` be PickScore's **post-layernorm CLS embedding before visual projection
and L2 normalization** (1280 coordinates for the default checkpoint). With frozen
PickScore visual projection `W`, normalized text embedding `t(c)`, and learned
logit scale `s`, the scalar reward is

```text
r(f,c) = exp(s) * normalize(W f) dot t(c)
g(c,x) = gradient of r with respect to f, evaluated at f(x)
H      = mean over prompts and balanced anchors of g g^T
U      = leading k eigenvectors of H
Hc     = mean over prompt c's anchors of (g^T U)^T (g^T U)
cost   = ((f - f') U) Hc ((f - f') U)^T / k
loss   = debiased_Sinkhorn(cost) + lambda * mean ||(f_student - f_original)(I-UU^T)||^2
```

Gradients are not centered or normalized, and the matrices get no ridge term.
`H` is explicitly materialized and accumulated/eigendecomposed in float64.
Geometry and features used during training are float32. Every prompt has exactly
half teacher and half original-student anchors. Extra teacher samples form the
fixed target bank. Samples are normally generated, without reward filtering.

Choosing the already normalized embedding instead would make this reward's
ambient feature gradient a prompt-only vector. The pooled coordinates retain
the normalization/projection derivatives and therefore anchor dependence. This
is one of the coordinate choices already implemented in the project's spectrum
analysis; it is not the much larger `pickscore-tokens` representation.

The default student executes **30 DDIM denoising steps**, with gradients through
the **last 8 steps**. Earlier steps run with the current adapted student under
`no_grad`; the boundary latent is detached. This is truncated backpropagation,
an approximation to the full-trajectory gradient. All denoising steps are still
used at inference. This does not make the student an 8-step model.

Trainable weights are LoRA adapters in SD1.5 UNet attention projections. LoRA rank
and the number of differentiable denoising steps are independent settings. Base
UNet weights, VAE, text encoder, PickScore, and all geometry stay frozen. The
decoder and PickScore image encoder still pass gradients to their inputs.

The original-student preservation output uses the **same initial noise**, prompt,
guidance, and deterministic DDIM schedule as the current student. Disabling LoRA
recovers the frozen original model without allocating a duplicate UNet.

Training first generates a batch of features without retaining image graphs,
computes the full batch OT/preservation feature gradient, then replays each image
through the final 8 denoising steps and backpropagates its feature-vector product.
All image gradients are accumulated before an optimizer update. With deterministic
sampling, zero adapter dropout, and fixed weights across replay, this applies the
chain rule to the same loss while keeping only one image's trajectory in memory.
It adds forward computation to reduce memory. Activation checkpointing is also
enabled for the UNet steps, VAE decoder, and PickScore vision encoder.

## Install and run

Use Python 3.10+ and a CUDA GPU. Run commands from the **repository root**, not from
inside `distillation`. Keep a matching CUDA PyTorch/torchvision pair; on Colab use
the preinstalled pair. The new dependencies are isolated from the existing
synthetic and preference requirements:

```bash
python -m pip install -r distillation/requirements.txt
python -m distillation.run all --config distillation/configs/colab_smoke.json
```

The notebook supports uploading the supplied source ZIP or using a checkout in
Google Drive. It also displays geometry diagnostics, training logs, and a paired
original/adapted image after you run it.

For a larger run, **replace `distillation/prompts.txt` with training prompts** (one
per line, or a JSONL file containing `{"prompt": "..."}` records and update the
config path). The included eight prompts only demonstrate the format; they are
not a research training set. Keep evaluation prompts separate.

```bash
python -m distillation.run all --config distillation/configs/pickscore_sdxl_sd15.json
```

Or execute/resume preprocessing stages independently:

```bash
python -m distillation.run cache-teacher --config distillation/configs/pickscore_sdxl_sd15.json
python -m distillation.run cache-original --config distillation/configs/pickscore_sdxl_sd15.json
python -m distillation.run geometry --config distillation/configs/pickscore_sdxl_sd15.json
python -m distillation.run train --config distillation/configs/pickscore_sdxl_sd15.json
```

`all` starts a fresh process for each stage so SDXL is unloaded before geometry
and training. Teacher inference uses CPU offload; training holds SD1.5 and
PickScore on the GPU. GPU memory requirements remain unmeasured. The smoke config
uses 512px teacher / 256px student images, 12 steps, 4 prompts, and 2 updates.
The larger config uses 1024px teacher / 512px student images and 30 steps.

Useful config keys:

| Key | Meaning |
| --- | --- |
| `gradient_steps` | Final denoising steps retained in the backward graph; default 8 |
| `anchors_per_source` | Anchors from each model for each prompt |
| `teacher_samples` | Total cached SDXL images per prompt, including anchor images |
| `rank` | Global preference-subspace dimension; must not exceed empirical numerical rank |
| `student_batch`, `teacher_batch` | Images per prompt in the empirical OT loss |
| `accumulation_steps` | Prompt minibatches accumulated per optimizer update |
| `epsilon` | Entropic regularization; passed to the existing `Transport` |
| `preservation_weight` | Complementary-feature penalty coefficient |
| `lora_rank` | Adapter capacity, independent of geometry rank and gradient steps |
| `precision` | `fp16`, `bf16`, or `fp32` for generation/UNet; PickScore and student VAE use fp32 |
| `*_revision` | Hugging Face revision or commit for each model/processor |

The supplied epsilon, preservation weight, rank, and learning rate are starting
values, not tuned settings. PickScore's logit scale and the pooled feature norm
affect loss magnitudes; inspect the separate losses before choosing a sweep.

## Saved results and resuming

Under the configured output directory:

- `images/`: float RGB tensors with generation seeds; no JPEG/PIL quantization.
- `protocol.json`: ordered training prompts, coordinate definition, model IDs,
  revisions, sampler, resolution, and anchor settings. Changing these requires a
  fresh output directory. Set immutable revision commits for a reproducible handoff;
  the convenient default `main` references can change upstream.
- `geometry.pt`: `H`, `U`, `Hc`, `root`, eigenvalues, per-anchor gradients, teacher
  features, original-student anchor features, and scalar reward diagnostics.
- `geometry-report.json`: spectrum, retained energy, numerical rank, anchor scores.
- `train.jsonl`: loss components, gradient norm, peak allocated CUDA memory.
- `checkpoint-XXXXXX/pytorch_lora_weights.safetensors`: Diffusers-loadable adapter.
- `checkpoint-XXXXXX/training-state.pt`: optimizer, scaler, adapter, RNG, config,
  and a hash of the geometry file for resume.
- `latest-checkpoint.txt`: most recently written checkpoint directory.

```bash
python -m distillation.run train \
  --config distillation/configs/pickscore_sdxl_sd15.json \
  --resume output/distillation/pickscore/checkpoint-000100

python -m distillation.sample \
  --checkpoint output/distillation/colab_smoke/checkpoint-000002 \
  --prompt 'A watercolor painting of two foxes under a cherry tree.' \
  --output output/distillation/preview
```

Resume allows extending `updates` and changing `checkpoint_every`; other config
values and the saved geometry must match. Resume from the latest checkpoint;
resuming an older checkpoint appends repeated step numbers to the existing log.
Existing complete cached images are reused. Do not regenerate geometry during a
training resume. Do not run multiple writers against the same output directory.

## Deliberate implementation choices and remaining validation

This uses the released pretrained PickScore model, as requested, instead of
fitting a new reward head. The cached spectrum from the earlier preference-data
experiment is not reused: the proposal calls for balanced SDXL/original-SD1.5
generated anchors for the actual training prompts, so this pipeline recomputes H.

Tensor resize/crop/normalization follows PickScore's processor configuration and
uses differentiable antialiased bicubic interpolation. Floating tensor resize
is not bit-identical to PIL's integer image preprocessing; the same tensor path
is used for anchors, teacher targets, references, and training. It should be
compared with the official scorer during later validation.

The standard exported LoRA works with Diffusers inference. `sample.py` creates a
qualitative paired preview through the standard inference pipeline; its dtype
and image postprocessing differ slightly from the training sampler, so it is not
an exact replay check. The notebook's initial check should establish finite
losses/gradients, nonzero parameter updates, usable memory, and checkpoint loading.
Neither two training steps nor anchor PickScore scores establish quality gains.
Held-out preference evaluation and the project's ablation sweeps remain separate.

API references used while implementing: [PickScore model card](https://huggingface.co/yuvalkirstain/PickScore_v1),
[DDIM scheduler](https://huggingface.co/docs/diffusers/api/schedulers/ddim),
and [Diffusers PEFT adapter API](https://huggingface.co/docs/diffusers/v0.35.1/api/loaders/peft).
