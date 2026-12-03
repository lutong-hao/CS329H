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
