# PickScore distillation

The validated **512×512 controlled OT experiment** is available in
[experiments/spot512](experiments/spot512/README.md), with
[the December 4 results](results/spot512-2026-12-04/README.md). It uses final-two-step
LoRA activation, checked Adam proposals, full-feature drift limits, and resumable
optimizer state. Use that experiment's entry points to reproduce those results;
the older pipeline and defaults below remain a separate workflow.

Train SD1.5 LoRA with selective Sinkhorn matching to cached SDXL images. The
current workflow separates **teacher targets** from **balanced teacher/original
student geometry anchors**, keeps the fitted geometry frozen, and uses the same
DDIM sampler, CPU-seeded latent generator, fp32 VAE, and fp32 adapter weights for
training, evaluation, and previews.

The stabilization work is described in [the validation and GPU run guide](docs/STABILIZATION.md).
CPU checks exercise real small Diffusers, CLIP, and PEFT models without downloads.
They validate implementation and numerical derivatives, not pretrained image
quality or CUDA mixed precision. No GPU training was launched by this update.

## Prepare data and geometry

Use Python 3.10+ with a matching CUDA PyTorch/torchvision installation, then:

```bash
pip install -r distillation/requirements.txt
python -m distillation.import_generated \
  --train /path/to/teacher_train --validation /path/to/teacher_validation \
  --output data/generated-all
python -m distillation.experiment \
  --manifest data/generated-all/manifest.jsonl --images / --allow-unlabeled \
  --train-pairs 500 --eval-pairs 50 --eval-samples 4 \
  --precision bf16 --output output/balanced-all --stop-after geometry
```

The importer uses **all recorded images**, including all four existing teacher
samples. It preserves the train/validation split and rejects test directories.
Image counts must be uniform across prompts; the launcher rejects mixed counts
instead of silently truncating them. Cached binary preference datasets remain
supported and naturally contain two teacher images per prompt.

The default comparison config uses four student samples, learning rate `1e-5`,
preservation weight `0`, gradient clipping `1`, ten DDIM steps with gradients
through the final eight, and four anchors per source when available. These are
**matching-only diagnostic defaults**, not a selected training recipe. Resolved
settings and model revisions are printed and saved. Preserve existing outputs;
changed anchor populations require new geometry and a new output directory.

## Controlled comparisons before training

```bash
python -m distillation.diagnostic_suite \
  --source output/balanced-all --output output/controls --updates 100
```

This writes a plan only. Add `--execute --max-seconds SECONDS` in a GPU environment to run the plan.
For the bounded seven-case Google Cloud pilot, see [the launch guide](docs/gce-pilot.md).
It compares preservation weights `0`, `0.001`, `0.01`; two versus four student
samples; direct reward optimization; local, global, mixed, and Euclidean costs;
and checkpointing/precision controls. Every condition reuses exact initialization,
prompts, and sample seeds. A failed condition stops execution with its report
preserved. Full fp32 and checkpointing-off controls may require more GPU memory.

Each diagnostic saves component gradient norms/cosines, LoRA module norms,
parameter updates, same-batch losses before/after updates, and diversity. Numerical
probes trace the denoising suffix, VAE, and PickScore encoder and hold the detached
prefix fixed for finite differences. No clipping threshold or preservation
normalization was changed to make the diagnostics appear better.

## Train and evaluate a selected configuration

The presets `distillation/configs/controlled-s{2,4}-p{0,0.001,0.01}.json` make
sample count and preservation weight explicit. Use a fresh output for each
configuration. `--resume` continues only a run with the same resolved settings;
it also reuses a completed geometry stage when the same command is repeated
without `--stop-after geometry`.

Evaluation uses original/adapted images with identical seeds and inference
settings. It reports PickScore, an independent frozen CLIP ViT-B/32 alignment
score, within-prompt diversity in both feature spaces, drift, and transport
improvement with prompt-bootstrap intervals. CLIP is an additional automated
measure, not human preference ground truth. Checkpoint/data/geometry hashes are
checked before evaluation. Initialization and optimizer/RNG states are retained.

For external SFT or DPO adapters, use the matched path:

```bash
python -m distillation.matched_evaluation --source output/balanced-all \
  --adapter /path/to/adapter --output output/matched-baseline
python -m distillation.sample --checkpoint /path/to/adapter --prompt 'A red bicycle'
```

Validation prompts are development data. Freeze the selected checkpoint with
`distillation.final_test --freeze` before opening a separate final test set; see
the [run guide](docs/STABILIZATION.md). The test evaluator reuses the training U
without fitting or optimizing on test prompts.

## CPU verification

```bash
pip install pytest
python -m pytest tests -q
```

Tests cover four-sample replay against direct differentiation, fixed-prefix
finite differences, activation checkpointing, actual generated-tensor checkpoint
round trips (including fp32 LoRA loading into a half-precision base), balanced
geometry, optimizer overflow/retry behavior, input hashes, splits, and experiment
stages. They use randomly initialized tiny models and do not download pretrained
weights. See [the recorded evidence](docs/cpu-validation.json).

Existing standalone spectrum/generated-teacher entry points remain available
under `distillation.run`, `distillation.spectrum`, and `distillation.cached_spectrum`.
The earlier cluster utilities and controlled diagnostic implementation were
brought forward from `lhao/training-artifacts` at `2d999b7`; archived run artifacts
remain on that branch. Historical reports there describe the old teacher-only,
two-image experiments and should not be interpreted as results for this revision.
