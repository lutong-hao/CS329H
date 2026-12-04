# Controlled OT at 512×512

This is the code used for the December 4, 2026 experiment: 128 training prompts,
32 accepted updates, 16 student samples per prompt, four prompts per update, and
96 development prompts with four evaluation seeds each. The
[results](../../results/spot512-2026-12-04/README.md) show a small, consistent
PickScore increase, not a demonstrated human preference improvement or a win
over diffusion DPO.

The experiment is isolated from the older `distillation` entry points on this
branch. `runtime/` preserves the four sampler/configuration/preprocessing files
used on the GPU. Their source hashes and the original experiment-script hashes
are in `source-provenance.json`. Publication changes package imports and paths;
it does not introduce the proposed 20-step/final-five-step model.

## Training behavior

- SD1.5 at 512×512, ten deterministic DDIM steps, CFG 7.5, strict FP32, rank-8
  attention LoRA. The frozen original model performs the first eight steps.
  LoRA acts only during the final two steps, at training **and inference**.
- Cached original prefixes are therefore independent of the trained adapter.
  Backpropagation through the final two steps is the correct derivative of this
  gated model. Always-on LoRA with a truncated derivative is a different method.
- Global `U` has rank 64. Per-prompt `H_c` is fitted from balanced teacher and
  original-student gradient second moments. The global fit gives equal prompt
  weight. Geometry is frozen during training, and development prompts never fit
  it. Teacher images are reused; no SDXL image generation occurs here.
- The primary arm is `gated_local`: converged, debiased entropic OT with float64
  marginal checks and both self-coupling derivatives. The outside-`U`
  preservation coefficient remains 0.01.
- AdamW proposes a step. Backtracking measures the actual objective and rejects
  proposals that fail to decrease it or exceed checked drift bounds. Rejection
  restores parameters and optimizer moments/counter. An uphill Adam momentum
  direction has a checked preconditioned-gradient fallback.
- Full-feature squared drift is checked against original within-prompt variance:
  at most 1% for each training-batch/guard prompt mean and at most 5% for each
  training-batch image. Eight fixed training guard prompts use two images each.
  These are finite-sample checks, not population guarantees.
- Every update saves parameters, optimizer state, history, before/after features,
  and guard features. Snapshots are also saved every eight updates.

`gated_pooled`, `gated4_local`, weighted targets, and covariance preservation are
separate diagnostic variants. The reported 32-update primary result uses none
of those changes. Pooling does not mix OT couplings across prompts.

## Installation and inputs

Use Python 3.10+ and an appropriate CUDA PyTorch installation for GPU work:

```bash
python -m pip install -r distillation/requirements.txt
python -m pip install pytest
```

Run commands from the repository root. Pretrained models use the pinned revisions
in `config512.json`. Cache generation overrides the sampler to the measured
512px, 10-step, FP32 policy; the trainer's CLI fixes the primary optimizer setup.
The configuration's teacher model fields are provenance for cached images and
are not a teacher-generation request.

Inputs and trained tensors are intentionally not stored in Git:

1. A selection JSON containing `{"prompts": [...]}`. Each record needs an integer
   `prompt_id`, text `prompt`, `split` (`train` or `heldout`), and `teacher_count`.
   The historical run used 128 training and 96 development records, with a fixed
   text-reviewed, deterministically shuffled training order. This was not a
   representative random sample of all 1,000 earlier training prompts.
2. A teacher manifest containing `{"prompts": [...]}`. Each record needs
   `prompt_id` and `teacher_images`; each image needs `path` (relative to the
   manifest directory) and its exact JPEG `sha256`. Use the existing verified
   SDXL-family teacher banks. The trainer encodes uncached images at 512px and
   saves teacher features. Complete cached teacher features can be reused.
3. To resume, the original cache, saved `checkpoint.pt`, and neighboring
   `history.json`. Restoring weights alone is not an exact optimizer continuation.

The original cache contains `conditioning.pt`, `reward-head.pt`,
`cache/<prompt_id>/<sample:03d>.pt`, and `teachers/<prompt_id>.pt`. Each student
record stores its seed, original feature/score, and detached `prefix` (final two
steps) and optionally `prefix4` (final four). Training regenerates the adapted
suffix as weights change; cached original images cannot replace that forward
pass. Tensor artifacts must come from your trusted experiment storage.

## Reproduce the measured setup

Generate **SD1.5 only**, or reuse an already complete compatible cache:

```bash
python -m experiments.spot512.gpu512_cache \
  --selection data/spot512/selection.json \
  --config experiments/spot512/config512.json \
  --output output/spot512/collected/spot512 \
  --expanded-prompts 32 --prefix-batch 1
```

This creates 16 student samples for every training prompt, four for every
development prompt, and expands the first 32 training prompts to at least
32 original samples and at least 64 total teacher/original anchors. Use the
default prefix batch of one: larger prefix batches were not accepted as a
validated speedup in the measured run.

```bash
python -m experiments.spot512.gpu512_train \
  --manifest data/spot512/teacher-manifest.json \
  --cache output/spot512/collected/spot512 \
  --output output/spot512/collected/main512 \
  --variants gated_local --prompts 128 --samples 16 --batch-prompts 4 \
  --epochs 1 --max-steps 32 --geometry-min 16 \
  --learning-rate 1e-4 --guard-prompts 8 --guard-samples 2 \
  --max-seconds 15000
```

`--check-gradient` adds an actual-objective finite-difference diagnostic at the
first update. The historical broad run followed a separate pilot that passed
this check. `--max-seconds` bounds the process, not the VM: configure cloud
shutdown/deletion separately. These commands neither launch nor manage a VM.

Continue the **same** experiment to 50 total updates (18 additional updates):

```bash
python -m experiments.spot512.gpu512_train \
  --manifest data/spot512/teacher-manifest.json \
  --cache output/spot512/collected/spot512 \
  --output output/spot512/collected/continued50 \
  --variants gated_local --prompts 128 --samples 16 --batch-prompts 4 \
  --epochs 2 --max-steps 50 --geometry-min 16 \
  --learning-rate 1e-4 --guard-prompts 8 --guard-samples 2 \
  --resume-checkpoint output/spot512/collected/main512/gated_local/checkpoint-0032.pt \
  --max-seconds 8500
```

This repeats training prompts in the next epoch. Adding prompts or changing the
target, geometry, sampler, or sample count is a new experiment; the objective
fingerprint prevents silently treating it as an exact resume. The stored Adam
learning rate is restored; `--learning-rate` remains its adaptive upper bound.
Use the same numerical environment for exact cache/geometry reproduction.

## Evaluation and export

Create a JSON job list such as:

```json
[
  {
    "label": "update-0032",
    "path": "output/spot512/collected/main512/gated_local/checkpoint-0032.pt",
    "active_steps": 2
  }
]
```

```bash
python -m experiments.spot512.gpu512_evaluate \
  --checkpoints jobs.json --output output/spot512/collected/evaluation \
  --cache output/spot512/collected/spot512 --samples 4 --max-seconds 1800
python -m experiments.spot512.analyze_evaluation \
  --scores output/spot512/collected/evaluation/update-0032/scores.json \
  --output output/spot512/evaluation-summary.json
python -m experiments.spot512.gpu512_roundtrip \
  --directory output/spot512/collected/main512/gated_local \
  --cache output/spot512/collected/spot512 \
  --output output/spot512/export-check.json
```

The full historical evaluation expects 96 complete development prompts. For a
predeclared smaller diagnostic use `--limit-prompts`. The bootstrap resamples
prompts with their paired seeds together. Intermediate checkpoints can use the
same job list with additional entries; only update 32 was evaluated on the full
development set in the reported run.

An exported `adapter/pytorch_lora_weights.safetensors` must be paired with
`adapter/inference-policy.json`: enable LoRA only at denoising indices `[8, 9]`.
Use `sample_gated` or the cached-prefix evaluator. Loading the adapter into an
always-on pipeline does not reproduce the trained model.

## CPU checks and saved-artifact analysis

```bash
python -m pytest experiments/spot512/tests -q
python -m experiments.spot512.audit_training_artifacts
python -m experiments.spot512.analyze_learning_curve
```

The artifact commands expect the historical collected layout beneath
`output/spot512/collected/`. Set `SPOT512_RUN_ROOT=/path/to/run` to use another
root. Standalone geometry, drift, and teacher-quality tools accept explicit
paths; inspect their `--help`. The learning-curve reconstruction uses the same
eight **training** guard prompts and two seeds at all 32 updates. It is not a
held-out accuracy curve. CPU tests include tiny real Diffusers/CLIP/PEFT models,
gradient finite differences, export/reload, OT self-coupling derivatives,
transactional optimizer state, strict resume, and prompt-cluster statistics.
They download no pretrained model weights and establish no CUDA performance
claim. The actual pretrained-model GPU evidence is recorded in the results.
