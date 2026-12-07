# Saved-checkpoint clipping diagnostic

This separate GPU experiment tests one counterfactual optimizer update from an
explicit immutable OT checkpoint. It never calls the training entry point,
changes a production job, or saves an adapter back into a training directory.
Run it from an isolated copy of the code with the existing training environment
and offline model cache. Keep the imported scientific modules identical to
those used by the checkpoint. The report records their hashes and the runtime.

The supported campaign uses FP32, full denoising derivatives, four prompt groups
per update and variable teacher banks with `match_teacher`. No precision,
sampling, preservation weight, learning-rate or accumulation overrides are
accepted. Every real teacher image and the matching number of student samples
are retained; padded slots never become observations.

For checkpoint step S, the batch uses the production prompt draws S*4 through
S*4+3 and the original `training-S-micro` seed namespace. The test preserves the
saved adapter and AdamW moments, betas, epsilon, parameter ordering and step
counters. It computes production's combined gradient once with native FP32
`.backward()` accumulation. Component gradients are separate float64 diagnostic
reductions and do not supply the optimizer gradient.

Thresholds 1, 5 and 10 each start from an independent restoration of that same
saved state and consume the same cached raw gradient. The first threshold is
repeated to check exact parameter/optimizer equality and repeated metric
agreement. Branches are not a four-update training sequence. A checkpoint at
the configured final step is permitted, but the next update is explicitly
labeled as beyond the configured training budget.

CPU validation, requiring PyTorch but no model downloads or GPU:

```bash
PYTHONDONTWRITEBYTECODE=1 "$PICK_VENV/bin/python" -B -m unittest discover \
  -s tests -p test_clipping_diagnostic.py -v
```

Submit from the isolated code directory with the account/partition and GPU
allocation appropriate to the cluster. Use absolute source/checkpoint/output
paths and a fresh output directory. `PICK_VENV` and `PICK_HF_HOME` must point to
the existing environment/cache, not empty directories under the isolated copy.

```bash
mkdir -p logs
sbatch --account="$PICK_ACCOUNT" --partition="$PICK_PARTITION" \
  cluster/clipping_diagnostic.sbatch \
  /absolute/ot-run /absolute/ot-run/checkpoint-000200 \
  /absolute/output/clipping-ot-checkpoint200 --thresholds 1 5 10
```

The wrapper reserves one GPU and one hour; this is a wall-time limit, not a
measured runtime estimate. Four full ragged prompt banks plus component VJPs
and four post-update measurement passes can take appreciably longer than one
training update. `--skip-component-gradients` omits only the extra component
VJPs; it explicitly marks their absence and still performs every clipping
branch and same-batch outcome measurement.

Read `report.json` and require `status: complete`, `source_unchanged: true`,
`code_unchanged: true`, and `repeat_check.passed: true`. The report includes pre/post-clipping norm, actual
parameter displacement, component gradient norms/cosines, component-gradient
dot actual displacement, and exact same-batch objective, PickScore and drift
before/after each branch. Progress and partial reports are written between
prompt groups and branches. A scheduler kill can leave a `running` partial
report; it is not a completed experiment.

Interpret the result as local sensitivity of the saved Adam state. That state
was built using the original clipping policy. This does not establish how
another threshold would train from initialization, or whether a local reward
increase generalizes. Do not equate raw-gradient scaling with the same factor
of Adam parameter movement. Component-gradient dot displacement is a local
linear prediction; the regenerated after-update metrics measure finite-step
behavior. Test several preselected batches/checkpoints and use matched held-out
evaluation before choosing a new training policy.

## Optional gradient localization

The default command is unchanged. Add the following options to the isolated
diagnostic command to measure where the gradient grows and inspect fractions
of the actual threshold-1 Adam update:

```bash
--localize-gradients --update-scales 1 0.1 0.01
```

Localization keeps all four saved prompt groups, every real teacher image, the
matching student counts, original seeds, and the production four-prompt mean.
The optimizer gradient remains the untraced native backward pass. Separate
traced component VJPs record feature cotangent norms, parameter/module norms,
and per-image adjoints through PickScore, the VAE, and all denoising steps.
Each prompt checks traced versus untraced components on its first seed and
checks their weighted sum against the native prompt contribution. Stage L2,
RMS, and maximum magnitudes are written to `gradient-stages-micro-*-prompt-*.json`;
`report.json` contains their hashes, per-prompt summaries, and measured U
orthogonality. Ratios describe these particular cotangents and coordinates,
not universal condition numbers or proof of numerical failure.

`--update-scales` evaluates the same four-prompt objective at fractions of the
actual threshold-1 displacement. It restores the post-update adapter exactly,
does not update optimizer moments again, and does not select a learning rate.
Read `branches[].update_scale_check` for measured changes, first-order
predictions, and parameter-storage rounding. All fractions use the same RNG
state as the before/after measurements.

Deeper checks are optional and restricted to one of the four saved prompt IDs.
For a checkpoint whose next batch contains prompt 179, for example:

```bash
--localize-gradients --update-scales 1 0.1 0.01 \
--diagnostic-prompt 179 --suffix-gradient-steps 1 2 4 10 \
--finite-difference-eps 0.0001 0.00003 0.00001
```

Suffix comparisons reuse the first image's exact complete forward trajectory
and full-bank cotangents while deliberately changing the derivative cutoff.
Their gradient differences are an ablation, not a correctness failure. Fixed
cotangent finite differences use the selected prompt's entire valid image bank,
the full saved derivative, fixed inputs, and the grad-enabled sampling/encoder
path. Each image graph is discarded before generating the next. Feature-level
loss derivative checks separately isolate the scalar loss from the generator.
Finite-difference interpretation remains manual: use a meaningful perturbation
range and inspect rounding rather than treating the smallest epsilon as best.

`--compare-checkpointing` additionally compares on/off derivatives on the first
seed of the selected prompt. If the off path runs out of GPU memory, the report
records `unavailable_out_of_memory`; that is not a passed derivative check.
The additional passes can substantially increase runtime. Use a fresh output
and an appropriate scheduler time allowance, inspect partial reports, and never
interpret an interrupted run as complete. The older probe/controlled CLIs assume
fixed-size teacher banks; use this ragged-aware diagnostic for this campaign.
