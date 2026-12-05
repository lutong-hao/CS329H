# Synthetic selective preference transport

The image-model extension is in [distillation/README.md](distillation/README.md):
PickScore `E[gg^T]` geometry, cached SDXL targets, and SD1.5 LoRA distillation
through the final eight denoising steps. It includes an unexecuted Colab notebook
and a small GPU-check configuration; GPU validation is still pending.

This repository implements the shared-space content/style experiment discussed for
SPOT-Diffusion. The primary adaptation method is the proposal's learned
preference-geometry **debiased Sinkhorn divergence plus complementary-feature
preservation penalty**. Both teacher and student are actual small conditional
diffusion models. There is no reward-maximization surrogate, regression to an ideal
target, particle-only optimization, or oracle geometry in the main training loop.

A consolidated report covers the setup, all completed studies, and
what to carry into the main image experiments:
[editable report](results/SYNTHETIC_REPORT.md) ·
[PDF](output/pdf/synthetic_findings_report.pdf).

Completed runs and interpretation are in [results/RESULTS.md](results/RESULTS.md).
The 8D pilot and three 16D replicates ran locally. Each larger replicate took
about 4–5 minutes and peaked below 251 MiB of process memory; all saved artifacts
and code occupy about 18 MiB. No VM was rented.

The completed focused 8D follow-up suite has
[results and interpretation](results/focused/RESULTS.md) and a
[reproducible protocol](results/focused/PROTOCOL.md). It varies reward data,
additional label noise, input-noise augmentation, reward architecture, retained
rank, output scale, Sinkhorn regularization, preservation strength, and adaptation
duration. It reuses pretrained generators within each seed and calls the same
adaptation function as the original experiments. Oracle-geometry conditions are
explicit diagnostic controls, separate from the learned-method results.

```bash
bash scripts/python.sh -m synthetic.focused --seed 0 --output results/focused
bash scripts/python.sh -m synthetic.focused --seed 1 --output results/focused
bash scripts/python.sh -m synthetic.focused --seed 2 --output results/focused
bash scripts/python.sh -m synthetic.focused_report --directory results/focused
```

Focused results include per-condition checkpoints, reward validation diagnostics,
paired differences from the common baseline, three figures, and per-seed CSV
metrics. Weak learned geometries are retained as experimental outcomes; only
teacher/original-student generator fidelity is required before adaptation.
Two additional diagnostics evaluate fresh samples on seen/held-out contexts and
expand adaptation-context coverage while keeping pretrained models fixed. There
are 78 completed adaptations across three seeds, using about 9.2 MiB of new
artifacts and less than 275 MiB of peak process memory. No VM was needed.

A [direct selective-closeness evaluation](results/focused/closeness/RESULTS.md)
compares saved models with the teacher in true preference features and with the
original student in the remaining features, separately for every held-out prompt.
It reports normalized conditional sliced-Wasserstein distances, independent-draw
sampling mismatch, and paired preservation drift. This is evaluation only;
training still uses the same learned-geometry OT plus preservation penalty.

The [neural-gradient and Diffusion-DPO benchmark](results/benchmark/RESULTS.md)
freshly trains the nonlinear reward head and repeats SPOT, adds Euclidean OT with
the same preservation projector, and implements the Diffusion-DPO denoising loss.
DPO uses the identical 20,000 observed comparison pairs, the same original student
as its frozen reference, shared noise/timesteps within pairs, and an explicit
velocity-to-epsilon conversion. All beta/learning-rate settings are reported;
the highlighted DPO settings are selected using validation loss only. A longer
DPO follow-up accounts for its cheaper updates. No oracle geometry is supplied to
either training method.

```bash
bash scripts/python.sh -m synthetic.benchmark --seed 0
bash scripts/python.sh -m synthetic.benchmark --seed 1
bash scripts/python.sh -m synthetic.benchmark --seed 2
bash scripts/python.sh -m synthetic.dpo_budget --seed 0
bash scripts/python.sh -m synthetic.dpo_budget --seed 1
bash scripts/python.sh -m synthetic.dpo_budget --seed 2
bash scripts/python.sh -m synthetic.benchmark_report
```

DPO optimizes preferences relative to the original student, while SPOT matches a
teacher in learned preference geometry. Report reward improvement, distribution
matching, preservation and prototype fidelity separately. A factorized synthetic
world does not inherently favor SPOT: ideal reward tilting also preserves a style
factor that is independent of reward. Equal update counts are not equal compute.

The [larger-data DPO baseline](results/dpo_large/RESULTS.md) extends this comparison
to the exact 200,000 observed comparisons used by the strongest reward. It reuses
the latest OT study's generators, held-out prompts, teacher reference samples and
validation geometry. Three seeds each cover six beta/learning-rate candidates and
seven endpoints through 12,000 updates. Both native preference-loss selection and
teacher-aware transfer/preservation selection are reported. The latter uses the
same validation objectives as OT and explicitly counts its teacher samples and
reward-fitting cost; neither changes the DPO training loss. All selections are
locked before test evaluation, and all candidate results are retained.

```bash
bash scripts/python.sh -m synthetic.dpo_large --seed 0
bash scripts/python.sh -m synthetic.dpo_large --seed 1
bash scripts/python.sh -m synthetic.dpo_large --seed 2
bash scripts/python.sh -m synthetic.dpo_large_report
```

The full protocol is in [configs/dpo_large.json](configs/dpo_large.json).

## Synthetic world

An item combines a content prototype and a style prototype, with small Gaussian
noise. A random orthogonal basis hides the factors. The true reward is
`r(x,c) = c^T A x`, where `A = Q diag(sqrt(eigenvalues)) Q^T` and the eigenvalues
sum to one. Content lies in the active space and style in its null space.

For each context, content is drawn with probabilities proportional to
`exp(beta * true_reward)`. The teacher has larger beta, so the defining population
has higher expected utility. Student style probabilities are `[.8, .1, .1]`;
teacher style probabilities are uniform. Teacher and student diffusion models
are pretrained independently on those populations. Actual generated teacher
quality is checked on validation contexts before adaptation.

## Exact method and boundaries

1. Train a two-hidden-layer nonlinear reward MLP using Bradley–Terry comparison
   likelihood on the full item and context vectors. Preference examples vary
   content and style independently; source labels cannot identify preferences.
2. Build a frozen anchor bank: half generated teacher, half original student.
3. Estimate `H = mean(g g^T)` using reward gradients with respect to item features,
   keep the leading `k` eigenvectors, and estimate each context's `H_c` from its
   projected anchor gradients. Freeze all geometry.
4. Sample the current student, compute uniform-weight context-specific transport
   to cached teacher samples, and update student weights through **every** DDIM
   sampling step. GeomLoss computes the debiased Sinkhorn divergence. The feature
   transformation includes the factor needed to implement exactly
   `(z-z')^T H_c (z-z') / k`, with no ridge or extra normalization.
5. Penalize the squared complementary feature difference between current and
   original student outputs using the **same initial noise**. The deterministic
   DDIM sampler makes this a consistent reference coupling.

The identity encoder is the synthetic counterpart of the frozen image encoder.
No hidden basis, true reward, ideal combination, or test metric is used in the
adaptation loss. Only the evaluator and synthetic data generator access truth.
The reward head checkpoint is selected on validation log loss. Test contexts are
disjoint from training and validation contexts. Adaptation reports final weights,
not a checkpoint selected using test results. All baselines use the same seed,
initial model, cached teacher bank, sampling budget, and learned preservation
projector. The Euclidean ablation uses cost `||x-y||^2 / d`; its cost scale differs
from SPOT, so a single regularization setting is not a tuned Pareto comparison.

Because the oracle reward is bilinear, its per-context geometry is rank one.
It matches conditional utility-score distributions; it does not identify every
content direction. Directions inside the global subspace but orthogonal to a
particular context's preference vector are not protected by either term for that
context. Geometry quality and this structural limitation must be distinguished.

## Running

On a fresh Linux VM, create `.venv` and install the requirements. Install a CPU
PyTorch wheel for a CPU VM, or the appropriate official CUDA wheel on a GPU VM;
avoid downloading CUDA libraries on a CPU-only machine.

```bash
python3 -m venv .venv
.venv/bin/pip install --no-cache-dir -r requirements.txt
bash scripts/python.sh -m unittest discover -s tests -v
bash scripts/python.sh -m synthetic.run --config configs/smoke.json --output results/smoke
bash scripts/python.sh -m synthetic.run --config configs/poc.json --output results/poc_seed0
bash scripts/python.sh -m synthetic.report results/poc_seed0
```

The current larger, replicated recipe is `configs/replicated.json`: 16 item
dimensions, four true preference directions, 256 training contexts, 50,000
comparisons, a wider teacher, 24 DDIM steps, and five adaptation conditions.

```bash
bash scripts/python.sh -m synthetic.run --config configs/replicated.json --output results/replicated_seed0 --seed 0
bash scripts/python.sh -m synthetic.run --config configs/replicated.json --output results/replicated_seed1 --seed 1
bash scripts/python.sh -m synthetic.run --config configs/replicated.json --output results/replicated_seed2 --seed 2
bash scripts/python.sh -m synthetic.aggregate results/replicated_seed0 results/replicated_seed1 results/replicated_seed2 --output results/replicated_summary
```

The replicated recipe additionally requires both pretrained models' mean squared
distance to the nearest style prototype, on validation contexts, to be at most
0.6. This is a data-generator fidelity check before adaptation, not an additional
training loss. The original `expanded` pilot reproduced style frequencies but
blurred the teacher's style modes. The `validated` pilot showed that longer
training with that architecture did not fix the problem and stopped before
adaptation. `replicated` uses a wider, shallower teacher and more training contexts.
Those exploratory pilots remain available for transparency and should not be
pooled with the replicated recipe.

Use `--device cuda` on a CUDA machine, or `--seed 1` with a fresh output directory
for an independent seed. The local launcher can reuse an existing research Python
environment under Intel compatibility mode without changing that environment.
The small `geomloss` package is installed under `.deps` locally. Set
`SYNTHETIC_PYTHON` to override interpreter selection.

Runs checkpoint completed stages and can restart with the same command. A changed
configuration requires a fresh output directory. `smoke` only checks execution;
it deliberately disables the scientific readiness gate and is not evidence of
method effectiveness. The proof of concept requires a positive validation teacher
utility advantage and more than 80% true-subspace recovery before adaptation.

## Outputs and interpretation

Each output directory contains the exact config, JSONL progress, reward and
geometry diagnostics, generated-sample metrics, compressed evaluation samples,
small checkpoints, and a summary with environment, runtime, peak process memory,
and frozen-model hashes. `synthetic.report` produces a CSV and a four-panel plot.
Ground-truth metrics include utility, the 1D empirical Wasserstein distance between
utility distributions, same-noise drift in the true null space, style frequencies,
distance to known content/style prototypes, and content variance. Nearest-style
frequency alone can hide invalid outputs; inspect prototype distances as well.

In particular, matching conditional scalar-utility distributions can move content
off the finite catalog. Prototype distance measures catalog fidelity, not distance
to the teacher distribution: it can increase while teacher-distribution mismatch
decreases. Report both measures to distinguish these outcomes. This experiment
does not add a catalog-validity penalty because that would change the proposed
methodology.

`results/environment.json` records the observed local library versions. No new
large PyTorch installation is retained: the initial disk-limited installation
attempt was removed, and execution reuses the existing research environment.

More repeated seeds and broader spectrum/capacity sweeps are needed before making
claims beyond proof of concept. The small synthetic data do not establish real
image-model effectiveness. No VM is provisioned by these scripts and no cloud
credentials are stored in this repository.

## Reward quality and geometry refresh

`configs/adaptive.json` compares longer reward training, 200,000 comparisons,
wider MLPs, and broader context/feature coverage. Reward checkpoints are selected
by validation comparison loss; true-gradient agreement is an evaluation audit.
The broader-support recipe samples new preference labels after perturbing items.
It changes context coverage and feature noise together, so it does not isolate
those two effects.

The adaptation comparison keeps the existing OT objective and original-student
preservation reference. Alongside fixed geometry, it refreshes geometry every
200 updates using either fresh original-student anchors (a sampling control) or
current-student anchors. Half the anchors remain fixed teacher samples. A
supplement evaluates geometry estimated entirely from student samples. Both the
OT metric and learned complement projector update; the reward remains frozen.
These refresh conditions extend the proposal's frozen-geometry methodology.

```bash
for seed in 0 1 2; do
  bash scripts/python.sh -m synthetic.adaptive --seed "$seed"
  bash scripts/python.sh -m synthetic.adaptive_student --seed "$seed"
done
bash scripts/python.sh -m synthetic.adaptive_report
```

The report is `results/adaptive/RESULTS.md`. It retains every predefined condition,
paired seed differences, held-out reward/gradient audits, independent-reference
preservation checks, and geometry-update histories. In this bilinear synthetic
world the true gradient is independent of the item, so any refresh benefit comes
from the learned reward's input dependence rather than changing true geometry.

## Teacher-sample and update efficiency

`configs/efficiency.json` fixes the stronger `broader_support` reward and compares
preference-weighted OT with Euclidean OT using the same learned-complement
preservation penalty. Teacher banks contain 4, 16, 64 or 256 outputs per context;
geometry anchors come from those same banks. Validation teacher samples obey
the same budget. Both methods receive preservation weights 0.1, 1 and 10,
selected on validation data separately for content-distribution and
utility-distribution matching. True factors are used only for test evaluation.

The study saves checkpoints at 100, 200, 400, 800 and 1,200 updates without
changing the training trajectory. It reports all declared targets and style
caps, including failures. Teacher-query savings are conditional on the existing
reward, which costs 200,000 preference comparisons upfront for either method.

```bash
for seed in 0 1 2; do
  bash scripts/python.sh -m synthetic.efficiency --seed "$seed"
done
bash scripts/python.sh -m synthetic.efficiency_report
```

Results are in `results/efficiency/RESULTS.md`, with raw grid metrics,
validation-selected policies, learning curves, and paired seed differences.

## Larger CPU experiment on Google Cloud

The recovery run uses `configs/cloud_64d_recovery.json`: **64 feature dimensions
and 8 preference dimensions**. The original 64D seed-0 pilot stopped before
reward training, OT, or DPO because the teacher's style-distance ratio was
2.102667, above the unchanged 2.0 readiness limit. The student passed. The
recovery doubles teacher pretraining from 20,000 to 40,000 updates and student
pretraining from 15,000 to 30,000 for every seed; other experimental settings
remain unchanged. Longer training is a proposed remedy, not a guarantee that
the quality gate will pass.

Recovery outputs use `/opt/cs329h64_recovery`, preserving the failed 64D pilot
under `/opt/cs329h64`. The 128D pilot was interrupted at the user's request and
its partial outputs remain on the separate, stopped 128D VM disk.

```bash
python3 scripts/build_cloud_bundle.py --config configs/cloud_64d_recovery.json \
  --destination output/cloud64_recovery --remote-root /opt/cs329h64_recovery \
  --reuse-python /opt/cs329h64/.venv/bin/python --job-hours 23.5
bash -n output/cloud64_recovery/startup.sh
# On the VM, from /opt/cs329h64_recovery:
/opt/cs329h64/.venv/bin/python -m synthetic.cloud_campaign \
  --config configs/cloud_64d_recovery.json --output results/cloud_64d --max-hours 23.5
```

The revised startup job reuses an existing Python environment when available,
otherwise installs the pinned dependencies. It runs all unit tests and a 64D
smoke test on the VM before training. New results are in
`/opt/cs329h64_recovery/results/cloud_64d`, with the final archive at
`/opt/cs329h64_recovery/results-cloud64d.tar.gz`. The VM is
`cs329h-synthetic-64d`; its launch record is `output/cloud64_recovery/launch.json`.
Cloud Console timed out when saving the full embedded bundle. The deployed
`output/cloud64_recovery/startup_reuse.sh` instead verifies the SHA256 of the
original archive already on the VM, extracts it into the recovery directory,
and replaces only the campaign time-budget driver and recovery config. The
full bundle remains available locally. Both startup scripts pass shell syntax
checks, and all 29 existing unit tests pass locally.

`configs/cloud_128d.json` declares the larger experiment: 128 feature dimensions,
8 preference dimensions, 64 content prototypes, 512 training contexts, and
200,000 shared preference comparisons. It reuses the existing learned-gradient
Sinkhorn objective, complement preservation penalty, and diffusion DPO loss.
Teacher banks have 16 or 256 samples per context. Both OT families try penalties
0.1, 1, and 10 at 400 and 1,200 updates. DPO tries six beta/learning-rate settings
with checkpoints through 12,000 updates. Selection uses validation data and is
saved before generator test evaluation. Rank, model capacity, and context
coverage also increase, so this is not an isolated test of ambient dimension.

The VM is one `e2-standard-4` in `us-central1`: 4 vCPUs, 16 GB RAM,
Debian 12, and a 20 GB standard persistent boot disk, without a GPU. The recovery
uses a 24-hour Compute Engine runtime cap and a 23.5-hour campaign timeout.
Success or failure leaves the VM running for inspection; the native runtime
cap eventually stops it, retaining the disk. These settings replace the original
six-hour cap, 5.5-hour campaign timeout, and immediate guest shutdown.
Seed 0 is a pilot: source-generator quality must pass before adaptation; seeds
1 and 2 run only if preceding seeds succeed and sufficient time remains.
Incomplete or failed pilots are retained rather than treated as successful runs.

```bash
python3 scripts/build_cloud_bundle.py
bash -n output/cloud/startup.sh
# On the VM, after installing dependencies:
python -m synthetic.highdim --seed 0 --smoke --output results/vm_smoke
python -m synthetic.cloud_campaign
```

The generated startup script embeds only Python code, tests, and JSON configs.
`output/cloud/manifest.json` records its hashes and exact contents. The local
128D smoke test verifies execution, not model quality or experimental results.
The startup script installs CPU PyTorch, runs unit tests and that smoke test,
then starts the full campaign. No cloud resources are created by the bundle
builder; the VM must be launched separately with the runtime limit configured.

On the VM, `/opt/cs329h/job.log` and serial output record progress. Results and
checkpoints are under `/opt/cs329h/results/cloud_128d`; normal exit also writes
`/opt/cs329h/job_exit_code.txt` and `results-cloud128d.tar.gz`. A hard runtime stop
may leave only partial outputs. Stopping retains the disk, so its storage can
remain billable. In newly generated bundles, restarting the VM does not retrain:
the startup guard leaves it running for inspection until the native runtime cap.
The earlier 15-minute restart shutdown has been removed. Deletion is a separate
action and is not part of this recovery.

### 64D continuation without generator early stopping

`configs/cloud_64d_continue.json` runs the same 64D/rank8 recovery protocol,
with `require_generator_ready: false`, as requested after the second readiness
failure. Generator metrics and pass/fail flags remain in `readiness.json` and
are printed in full; failing thresholds no longer stops this exploratory run.
OT, preservation penalty, reward training and diffusion DPO are unchanged.
The continuation copies completed seed0 teacher/student checkpoints only after
checking the complete base config, records their hashes and prior diagnostics,
and writes to `/opt/cs329h64_continue/results/cloud_64d`. Both prior pilots remain
intact. Seeds 1 and 2 train their own generators. The VM retains its 24-hour STOP
cap and the campaign budget is 23.5 hours. Job exit leaves the VM running.
Deployment script and launch status: `output/cloud64_continue/`.
