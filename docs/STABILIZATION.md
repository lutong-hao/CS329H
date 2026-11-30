# Validation and the next GPU run

## What changed

1. **One sampling path.** Previews now use `StudentSampler`, including CPU fp32
   latent construction, deterministic DDIM, fp32 VAE decoding, and exact fp32
   adapter restoration. Training and evaluation already use this sampler.
2. **Observable derivatives.** `probe --numerics` and controlled diagnostics
   record stage VJPs and module gradient norms. Checkpointing on/off and finite
   differences reuse a fixed detached prefix. Finite differences report several
   step sizes, because fp16 rounding can obscure a small directional derivative.
3. **Explicit optimization controls.** Matching-only is the initial default.
   Preservation weights 0, .001, and .01 are compared with identical saved
   initialization, prompts, noise, and teacher targets. Raw preservation remains
   a sum over complement dimensions, averaged over images; it is not silently
   dimension-normalized. Clipping remains enabled at 1.0.
4. **Larger empirical distributions.** All imported teacher samples are retained;
   sample-wise replay differentiates the complete coupled multi-image OT loss.
   Increasing accumulation of two-image problems is not used as a substitute
   for four-image problems. Diversity is measured within each prompt.
5. **Balanced frozen geometry.** Cached geometry now has a separate anchor bank.
   Equal numbers of teacher and original-student gradients determine H, U, and
   Hc. Teacher targets remain teacher-only. Only training anchors fit U. The
   low-rank local metric is retained, with global/mixed/Euclidean ablations.
6. **Matched evaluation and provenance.** Independent CLIP alignment/diversity,
   reward/metric agreement, checkpoint/data/geometry hashes, initial adapter,
   optimizer/scaler/RNG state, and an explicitly gated final-test path are saved.

## CPU evidence and limits

Run `python -m pytest tests -q` after installing the dependencies and pytest.
`docs/cpu-validation.json` records the local run and finite-difference evidence.
Tiny randomly initialized **real Diffusers UNet/VAE, CLIP, and PEFT** modules run
through the production sampler, rather than a mocked sampler. Tests compare
checkpointed/uncheckpointed derivatives and generated tensors after adapter export
and reload. A four-image Sinkhorn replay gradient is compared with direct
backpropagation; an actual CPU optimizer step decreases that fixed objective.

These checks do not establish improved pretrained quality, solve large CUDA
model gradients by themselves, or validate CUDA fp16/bf16 kernels. The GPU
controls below are the remaining empirical checks. Numerical warnings or
finite-difference disagreement are evidence to inspect, not an instruction to
increase clipping or divide gradients by the number of denoising steps.

## Google Compute Engine preparation

No VM, GPU job, or billable resource has been created. On the selected Compute
Engine GPU VM, use the `pickscore-distillation` branch and a Python 3.10+
environment with compatible CUDA PyTorch and torchvision. Keep model/data/output
caches on a disk with sufficient space and retain outputs across VM restarts.

Install `distillation/requirements.txt`, run the CPU tests, then import the
existing teacher train and validation directories with `distillation.import_generated`.
Copy both metadata files (`run.json`, `metadata.jsonl`) and all referenced PNGs;
the importer checks their hashes. Do not copy or open the test directory yet.
The README's preparation command stops after geometry. Use a supported explicit
precision (`bf16` or `fp16`), rather than allowing CPU preparation to resolve an
implicit precision differently from the later GPU run.

Inspect `geometry-report.json`, especially `anchor_population`, eigenvalues,
retained energy, teacher counts and the split provenance. Balanced geometry
requires original-student inference, but never loads SDXL teacher weights.

Write a controlled plan into a new directory:

```bash
python -m distillation.diagnostic_suite --source output/balanced-all \
  --output output/controls --updates 100
```

To execute, use a **different fresh output directory** and add `--execute --max-seconds SECONDS` for an explicit total deadline.
Each condition is a separate process so model allocations are released between
runs. Conditions share the first condition's exact `initialization.pt`.
The plan includes fp32, bf16, and fp16 controls; run only supported precisions
on the chosen hardware, preserving the plan and recording any skipped cases.
An unsupported precision or insufficient memory fails visibly; no fallback
silently changes the condition. Set smaller diagnostic prompt counts in
individual commands when needed; do not reinterpret that as a matched run.

Review same-batch loss changes, component gradient angles/norms, reward-gradient
alignment, replay errors, stage amplification, actual parameter deltas, and
student/original/teacher diversity. Select a preservation weight using matching
improvement and an explicitly chosen acceptable drift on development prompts.
Do not choose it by total loss alone. Direct reward optimization uses the same
sampler and is a control for generator optimization, not a replacement objective.

For subsequent longer runs, use one of the explicit configs in
`distillation/configs/controlled-*.json` and a new experiment output. Keep the
sampling protocol, seed, evaluation samples and data constant across controls.
Checkpoints include step zero and exact optimizer/RNG states; preserve them.
Use matched evaluation for SFT/OT/DPO comparisons. The inherited Diffusion-DPO
training utility still takes binary preference pairs; it does not infer pair
labels for a four-image target bank.

## Untouched final test

Once development selection is finished, freeze the source/checkpoint hashes:

```bash
python -m distillation.final_test --source output/selected-run \
  --adapter output/selected-run/checkpoint-001000 \
  --selection output/final-selection.json --freeze
```

This command never reads test images. Then evaluate a complete generated SDXL
**test** directory with the same schema as the train/validation directories:

```bash
python -m distillation.final_test --source output/selected-run \
  --adapter output/selected-run/checkpoint-001000 \
  --selection output/final-selection.json \
  --test /path/to/teacher_test --output output/final-test
```

The contract must match exactly. Test prompts and image hashes must be disjoint
from training **and development** inputs. U is frozen; local test metrics are
constructed from fixed teacher/original-student anchors, never adapted outputs.
Results use the shared evaluator with the `final-test-evaluation` seed namespace.
Changing the selected checkpoint after looking at these results makes that set
development data; software cannot make a previously inspected test set untouched.
