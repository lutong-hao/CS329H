# Diagnose optimization before scaling the dataset

The current evidence supports investigating both optimization and the matching
objective. It does not establish that the subspace should already give a large
reward gain, or that frequent clipping alone is a bug. The first GPU derivative
probes disagreed substantially; corrected comparisons and smaller perturbations
now provide a usable strict-fp32 numerical reference for one checkpoint/prompt
(section 1b). This supports short controlled experiments, not validation of the
original fp16 runs or a claim of improved quality. Keep existing runs immutable
and use new output directories.

## What the saved runs establish

- The 1,000-update run clipped 96.2% of updates; its median pre-clipping norm was
  13.1034 against a threshold of 1. Lowering the learning rate reduces parameter
  movement but does not directly reduce the gradient at the same parameters.
- At learning rate `1e-5` and preservation weight `0.01`, mean held-out PickScore
  gain was `+0.0280` after 100 updates and `+0.0283` after 1,000. Both paired
  confidence intervals include zero. Longer training has not demonstrated a gain.
- Correlation across the 50 development prompts between transport improvement
  and reward gain is about **0.839 for the 100-update run** and **0.731 for the
  1,000-update run**. This is useful descriptive evidence, not a guarantee that
  a transport gradient is a reward-improving direction.
- Across all 500 old training matrices, numerical rank is two, median effective
  rank is about **1.0022**, and the leading direction carries about **99.9764%**
  of local energy. More anchors might improve estimation without changing this
  concentration. Do not discard the local metric solely because it is low rank.

Keep clipping at `1`, the existing summed squared preservation definition, and
the eight-step truncated derivative for the first controls. Do not divide
gradients by eight or normalize preservation by dimension without declaring a
different objective and recalibrating its weight. AdamW parameter updates are
logged directly; the raw gradient norm alone is not the actual update size.

## Three different sample counts

| Quantity | What it changes | What it does not do |
|---|---|---|
| Number of training prompts/comparisons | Coverage and estimation of global H and U | Supply more anchors for any one prompt |
| Anchor count per prompt | Estimate of that prompt's frozen H_c | Increase the number of student images in an OT problem |
| Student/teacher images per OT problem | Empirical distributions used by matching | Become larger merely by accumulating several two-image losses |

For balanced geometry, let `m` be the number of distinct anchors from each
source. Evaluate scalar PickScore feature gradients `g` at teacher images and
at frozen original-student images with the **same prompt**, and set

```text
H_c = (1 / (2m)) sum_{a in teacher and original anchors} (U^T g_a)(U^T g_a)^T
H   = mean over training prompts and their balanced anchors of g_a g_a^T
U   = leading k eigenvectors of H
```

Fit H and U on training prompts only. Freeze U, H_c, and the teacher targets
before optimization. Held-out prompts have separate frozen local metrics; they
never contribute to fitting global H/U. The local matrix remains a second
moment, so adding anchors does not multiply its scale by the number of images.
With 2+2 anchors its rank is at most four; with 4+4, at most eight (and at most
`k` in either case). The realized effective rank can remain close to one.

For the normalized PickScore head, writing `u = Wf / ||Wf||` and normalized
text `t` gives `g = alpha W^T (t - u(u^T t)) / ||Wf||`. The shared prompt term
can make gradients at different images align strongly. More anchors help test
the concentration; they do not automatically create new reward directions.
The quadratic metric also measures magnitude, not the sign of a reward change.

**Use the existing four SDXL images per prompt first.** Compare 2+2 and 4+4
anchors while keeping four teacher targets, the same prompts, student settings,
and optimization budget. A future 8+8 comparison requires eight distinct
teacher images for each prompt. Repeating images is not additional evidence.
Likewise, 10,000 public pairs across different prompts do not provide 10,000
anchors for a single H_c. The current public selector keeps one pair per prompt;
a larger same-prompt bank needs a separate grouping/validation step or generation.

## Implemented changes and remaining limits

- Training, evaluation, and previews share `StudentSampler`: CPU float32 seeded
  noise followed by native-precision casting, the same DDIM schedule, and a
  float32 VAE. Checkpoint verification compares actual generated tensors from
  the saved training adapter and exported/reloaded weights, before PNG rounding.
- `probe.py` can trace adjoints at denoising steps, VAE boundaries, PickScore
  encoding stages, and LoRA modules. It reports matching/preservation/reward
  gradient norms and angles, with AMP scaling removed. Checkpointing comparisons
  use identical inputs and feature cotangents.
- Finite differences freeze the detached prefix **once at the unperturbed
  adapter**. Perturbations evaluate only the differentiable suffix. Recomputing
  the prefix would test a different derivative from eight-step backpropagation.
- `controlled_diagnostic.py` measures same-batch losses before and after every
  actual optimizer update. Component-gradient dot update values are truncated
  first-order predictions; the measured after-loss recomputes full generation.
  It saves exact initial/final adapter, optimizer, scaler, and RNG states.
- Two/four student images and available teacher targets use the existing
  coupled-loss/replay implementation. Matching is differentiated jointly in
  feature space, then each generated image is replayed individually.
- Geometry anchors and teacher targets are separate. New banks save hashes,
  conditional eigenvalue spectra, numerical/effective ranks, and original-anchor
  identities. Evaluation checks available geometry/checkpoint receipts and
  matches the saved sampler, scorer, prompt, seed, and sample-count contract.
  Historical missing receipts are explicitly reported as unverified.
- Evaluations now record feature, projected/complement, and pixel diversity.
  These are descriptive spread measurements, **not independent quality scores**.
- Probes, fixed-set evaluations, and held-out evaluations also compare the
  frozen quadratic metric with observed squared PickScore differences. Records
  label teacher/original/current pairs. Inspect those groups separately rather
  than relying on one pooled correlation, especially at zero LoRA where some
  original/current pairs coincide. Pairwise records share samples and are not
  independent observations. The quadratic is reported without the OT `/k`
  scale factor, to compare it to squared reward units; the training loss is
  unchanged.

The CPU tests include real tiny Diffusers UNet/VAE/DDIM models, adapter reload,
checkpointing gradients, fixed-prefix finite differences, balanced geometry,
cached-data resume, and integrity failures. They do not validate full-model GPU
backpropagation or prove that a scientific modification improves reward.
Independent quality evaluation and a sealed final test set still need to be
established before making a final method comparison. The existing 50 prompts
are development data because they have been inspected repeatedly.

## Cluster sequence

First transfer the source using step 1 of [NEXT_EXPERIMENTS.md](NEXT_EXPERIMENTS.md).
All commands below run in **Bash in the logged-in cluster terminal**, from the
repository. No heavy computation runs on the login node. Reuse the installed
environment and model cache; do not download checkpoints onto the laptop.

```bash
cd /path/to/cluster/repository
source cluster/env.sh
pick_slurm=(--account="${PICK_ACCOUNT:?set account}" \
            --partition="${PICK_PARTITION:?set partition}")
mkdir -p logs
PICK_DIAG_SOURCE="$PICK_OUTPUT_ROOT/generated-pilot-lr1e-5-pres1e-2-u1000"
PICK_DIAG_CHECKPOINT="$PICK_DIAG_SOURCE/checkpoint-001000"
```

### 1. Check the sampler and real-model backward pass

```bash
sbatch "${pick_slurm[@]}" cluster/sample.sbatch \
  --checkpoint "$PICK_DIAG_CHECKPOINT" --prompt 'A red bicycle beside a brick wall' \
  --output "$PICK_OUTPUT_ROOT/sampler-roundtrip-v2" --verify-checkpoint

for pick_precision in fp16 fp32; do
  sbatch "${pick_slurm[@]}" --time=02:00:00 cluster/probe.sbatch \
    --output "$PICK_DIAG_SOURCE" --checkpoint "$PICK_DIAG_CHECKPOINT" \
    --destination "$PICK_OUTPUT_ROOT/probe-numerics-$pick_precision-v2" \
    --prompts 1 --precision "$pick_precision" --trace-gradients \
    --compare-checkpointing --finite-difference-eps 0.01 0.003 0.001
done
```

Start with one prompt because full-model fp32 and repeated finite differences
can be expensive. Increase to four fixed prompts after a successful check.
Compare the **checkpoint phase** across precisions: it restores identical
float32 adapter tensors. Fresh zero-effect LoRA can have different A-matrix
rounding across native precisions despite identical seeds. Base model arithmetic
and the final cast of the same noise intentionally differ in this ablation.

Inspect `sampling-report.json` and each probe's `report.json`. A warning or
failed job needs investigation; a small forward replay difference alone is
insufficient. Look for checkpointing VJP agreement, finite-difference agreement
over a useful epsilon range, and where stage adjoints grow. fp16 finite
differences can be dominated by rounding; use fp32 as the primary numerical
check. Use gradient alignment and actual loss changes to decide whether large
gradients are a problem, rather than the clipping fraction alone.

### 1a. Isolate the failed GPU derivative checks

The first GPU checkpoint round-trip produced identical image tensors. That
validates export/reload and the forward sampler for that case; it does not
validate derivatives. The fp16 probe failed its checkpointing comparison, and
the fp32 probe completed **with warnings**. In the fp32 checkpoint phase,
the analytic directional derivative was about `+23.35`, while central
differences were negative at all three tested perturbations. This remains an
unresolved check, not approval to train or evidence that the transport objective
itself is wrong. fp32 alone did not resolve the discrepancy.

CPU feature-level checks using cached real geometry and surrogate student
features agreed closely with transport autograd. They did not use the actual
checkpoint's generated features and cannot clear its GPU backward pass.
The next probe separates the scalar loss from generation and checks whether
tracing changes the gradient comparison. Transfer the updated code first,
then reuse `PICK_DIAG_SOURCE` and `PICK_DIAG_CHECKPOINT` from the setup above:

```bash
sbatch --account="${PICK_ACCOUNT:?set account}" \
  --partition="${PICK_PARTITION:?set partition}" \
  --time=02:00:00 cluster/probe.sbatch \
  --output "$PICK_DIAG_SOURCE" --checkpoint "$PICK_DIAG_CHECKPOINT" \
  --destination output/probe-isolation-fp32-v3 \
  --precision fp32 --phases checkpoint --prompts 1 \
  --trace-gradients --compare-checkpointing --strict-numerics \
  --isolate-gradients \
  --finite-difference-eps 0.01 0.003 0.001 0.0003 0.0001
```

Use a new destination if that directory already exists. The two-hour request
is a time allowance, not a runtime estimate. This opt-in run examines only
the saved checkpoint, with the same adapter tensors throughout. Strict
numerics disables TF32, selects math SDPA, and enables deterministic algorithms
in warning mode; inspect any nondeterminism warnings rather than assuming
bitwise reproducibility.

After the job finishes, print the numerical checks without the large stage logs:

```bash
.venv/bin/python cluster/inspect_followups.py \
  --probe output/probe-isolation-fp32-v3
```

The `--probe` option also accepts `report.json` directly and can be repeated to
compare runs. Missing or partially written reports are reported without failing
the inspector. Inspect these separate checks:

- Repeated unperturbed evaluations show observed repeat variation. Zero variation
  does not bound rounding errors in perturbed forwards.
- Feature-level differences hold the generated features as independent inputs
  and test each scalar loss. `--feature-difference-eps` defaults to
  `0.1 0.03 0.01` and is independent of the parameter perturbations above.
- Generator differences hold feature cotangents and the unperturbed detached
  prefix fixed. This isolates the sampler/encoder VJP from changes in the
  transport solution or loss gradient.
- Checkpointing comparisons use matching tracing settings on both paths;
  separate trace-on/off comparisons test the diagnostic instrumentation itself.

`--isolate-gradients` requires `--finite-difference-eps`. Look for agreement
across a useful perturbation range, not just the smallest epsilon. Loss-level
failure points toward the objective or its numerical solver; fixed-cotangent
failure points toward generation, encoding, instrumentation, or numerical
resolution. If both pass but the complete loss check fails, inspect changes in
the loss cotangent and nonlinear effects at the tested perturbation sizes.
Keep the objective, clipping threshold, and preservation normalization unchanged
while isolating the cause. Run step 2 only after these findings are understood.

### 1b. Smaller perturbations provide a usable strict-fp32 reference

The follow-up used the same checkpoint and prompt 365, with the same frozen
prefix and strict fp32 settings. At parameter epsilon `3e-5`, fixed-cotangent
finite-difference relative errors were **2.66% matching**, **1.94% preservation**,
and **0.20% negative reward**. The full objective error was **1.88%**. At `1e-5`,
preservation and the full objective were within 1.1% and 1.8%, respectively;
matching and reward were within 3.0% and 4.4%. Errors generally worsened at `3e-6`.
Stored parameter perturbations differed from their intended directions by
approximately 0.8%, 1.2%, and 1.5–1.6% at these three scales.

Together with the earlier replay, checkpointing, tracing, and feature-loss
checks, this supports proceeding to small strict-fp32 optimization controls.
It does not prove rounding accounts for every residual, certify all prompts,
or validate the original fp16 training path. Further shrinking epsilon is not
the next useful experiment. Keep the current objective and geometry while
checking what the optimizer actually does.

### 2. Fit a tiny fixed training set

Transfer the updated code first. Keep the same numerical reference policy for
these four short controls:

```bash
PICK_DIAGNOSTIC_PRECISION=fp32 \
PICK_DIAGNOSTIC_STRICT_NUMERICS=1 \
PICK_DIAGNOSTIC_CHECK_FROZEN_UPDATE=1 \
PICK_DIAGNOSTIC_PROMPTS=4 \
PICK_DIAGNOSTIC_STUDENT_SAMPLES=2 \
PICK_DIAGNOSTIC_TEACHER_SAMPLES=2 \
PICK_DIAGNOSTIC_UPDATES=20 \
PICK_DIAGNOSTIC_EVALUATE_EVERY=5 \
PICK_DIAGNOSTIC_GRADIENT_EVERY=5 \
sbatch "${pick_slurm[@]}" --export=ALL --array=0-3%1 cluster/controlled.sbatch \
  "$PICK_DIAG_SOURCE" "$PICK_OUTPUT_ROOT/fixed-training-strict-fp32-v5"

.venv/bin/python cluster/inspect_followups.py \
  --controlled "$PICK_OUTPUT_ROOT/fixed-training-strict-fp32-v5"
```

This runs selective matching with preservation `0.01`, `0`, and `0.001`, plus
direct PickScore optimization, with identical initial settings and four fixed
training prompts/noises for 20 updates. Each control starts with fresh zero-effect
LoRA and a fresh AdamW optimizer; the source supplies its frozen geometry and
teacher features, not its trained checkpoint. The array runs one GPU job at a
time. Compare `initial_adapter_sha256` and the fixed plans across all controls;
the adapter hash excludes configuration differences between objectives.
For cross-precision optimization controls, the Python diagnostic accepts
`--initial-state PATH/initial-state.pt`, requiring identical source hashes and
fixed sample plan, so the exact adapter/RNG state can be reused.

Selected updates record both the actual parameter displacement and separate
losses with the unperturbed denoising prefix held fixed. These frozen-prefix
loss changes can be compared to the truncated gradient dot displacement,
allowing for finite-step effects. The ordinary same-batch before/after losses
regenerate the whole prefix and measure practical training behavior; they are
not a numerical equality test for the truncated derivative. The settings and
numerical policy are saved in each report. The new flags are opt-in and do not
change ordinary training defaults.

Use same-batch transport reduction, reward change, outside-subspace drift,
component-gradient angles, and actual update vectors to choose a preservation
weight. If direct reward cannot improve these fixed examples, first resolve the
sampler/optimizer/numerics. If it can but matching cannot, investigate matching
geometry, sample bias, and surrogate alignment. Neither outcome alone proves
what happens on new prompts.

### 3. Reuse four teacher images and compare OT sample counts

Set `PICK_TEACHER_TRAIN` and `PICK_TEACHER_VALIDATION` to the existing completed
teacher run directories, as in [CLUSTER_SETUP.md](CLUSTER_SETUP.md). Their
`run.json` and `metadata.jsonl` must describe four distinct samples per prompt.
Use a fresh manifest directory; an existing two-image manifest is not expanded
by changing an environment variable.

```bash
export PICK_SOURCE=generated
export PICK_IMPORT_SAMPLES=4
export PICK_GENERATED_DATA="$PICK_PROJECT_ROOT/data/generated-four-v2"
export PICK_CONFIG="$PICK_REPO_ROOT/distillation/configs/comparison64-teacher4.json"
export PICK_RUN_NAME=generated-teacher4-geometry-v2
pick_prepare_id=$(sbatch "${pick_slurm[@]}" --parsable cluster/prepare.sbatch pilot)
sbatch "${pick_slurm[@]}" --dependency="afterok:${pick_prepare_id%%;*}" \
  cluster/gpu.sbatch geometry
```

The CPU job validates/imports the existing images and prepares the model cache;
the GPU job builds geometry and stops before training. After it completes,
compare these three fixed-training controls with the **same four-image geometry
bank**. This isolates OT sample counts from geometry changes. Each array also
runs the preservation/direct-reward controls from step 2.
These controls have equal optimizer update counts; four student samples use
more generation/replay compute per update than two. Record both budgets.

```bash
PICK_FOUR_SOURCE="$PICK_OUTPUT_ROOT/generated-teacher4-geometry-v2"
for pick_counts in '2 2' '2 4' '4 4'; do
  read -r PICK_DIAGNOSTIC_STUDENT_SAMPLES PICK_DIAGNOSTIC_TEACHER_SAMPLES <<< "$pick_counts"
  export PICK_DIAGNOSTIC_STUDENT_SAMPLES PICK_DIAGNOSTIC_TEACHER_SAMPLES
  sbatch "${pick_slurm[@]}" --array=0-3%1 cluster/controlled.sbatch \
    "$PICK_FOUR_SOURCE" \
    "$PICK_OUTPUT_ROOT/fixed-s${PICK_DIAGNOSTIC_STUDENT_SAMPLES}-t${PICK_DIAGNOSTIC_TEACHER_SAMPLES}-v2"
done
unset PICK_DIAGNOSTIC_STUDENT_SAMPLES PICK_DIAGNOSTIC_TEACHER_SAMPLES
```

Each array limits itself to one GPU, but different arrays can run concurrently.
Submit one at a time if only one GPU should be occupied. Compare within-prompt
diversity with the frozen original student and teacher targets. More diversity
alone is not better quality; inspect matching and reward jointly.

### 4. Compare balanced 2+2 and 4+4 anchors

Keep the same four-image manifest from step 3. These presets both use four
teacher targets, four student images, rank 64, learning rate `1e-5`, preservation
`0.01`, and clipping `1`; only the geometry anchor count differs between them.
All comparison presets pin the student, PickScore, and processor revisions to
the existing 1,000-update pilot. Check the printed/saved resolved configurations
before comparing runs, including the pinned revisions and precision.

```bash
for pick_anchors in 2 4; do
  export PICK_CONFIG="$PICK_REPO_ROOT/distillation/configs/comparison64-balanced${pick_anchors}.json"
  export PICK_RUN_NAME="generated-balanced${pick_anchors}-geometry-v2"
  pick_prepare_id=$(sbatch "${pick_slurm[@]}" --parsable cluster/prepare.sbatch pilot)
  sbatch "${pick_slurm[@]}" --dependency="afterok:${pick_prepare_id%%;*}" \
    cluster/gpu.sbatch geometry
done
```

After reviewing the geometry reports, run the same `controlled.sbatch` array
on each new geometry source with `PICK_DIAGNOSTIC_STUDENT_SAMPLES=4` and
`PICK_DIAGNOSTIC_TEACHER_SAMPLES=4`. Compare with the teacher-only four-image
control. Record local spectra, held-out energy, actual fixed-batch optimization,
drift, diversity, and reward-gradient alignment. Rebuilding U is part of this
balanced-anchor comparison; it is not an isolated change to H_c alone.

H_c remains part of the proposed method. Euclidean matching is already an
explicit `--mode euclidean` diagnostic. Global-only weighting and local/global
mixtures are further ablations, not silent substitutes for H_c, and are not
implemented by these presets.

### 5. Only then scale and evaluate

Choose settings on development data. Train selective matching and DPO with the
same prompt split and target provenance, report both updates and compute, and
evaluate through `distillation.matched_evaluation` with the same generation
settings. Larger gradient accumulation reduces update variance but is separate
from the two/four-image OT experiment. Do not claim that 10,000 pairs will fix
the objective before these checks.

Keep the final prompt test set untouched until choices are fixed, add an
independent evaluator or blinded human comparisons, and repeat training seeds
for uncertainty beyond one adapter. No new GPU jobs, model downloads, large
checkpoint downloads, or final-test evaluation have been performed by preparing
these changes.
