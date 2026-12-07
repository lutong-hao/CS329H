# Results review: start here

This branch includes the updated cluster/training implementation, tests, and a
compact archive of downloaded evidence, together with portable analysis scripts.
Personal account and machine details are removed from public metadata. Private
originals and public copies have separate hashes where redaction changes bytes.
No new GPU experiment was run for this handoff.

## What we completed

We reused cached SDXL images, extracted frozen PickScore features and reward
gradients, fitted a rank-64 subspace, and trained SD1.5 UNet LoRA adapters. The
generated-image pilot uses 500 training prompts and 50 held-out development
prompts, with two teacher images per prompt. Geometry fitting and optimizer
updates exclude the held-out prompts.

The fitted subspace retains **83.71% of training gradient energy** and **76.42%
of held-out gradient energy**. These are measures of gradient coverage, not
predicted percentages of reward improvement. The training objective is
transport toward teacher features plus a weighted penalty on feature changes
outside the subspace; it does not directly maximize PickScore.

## Main results and their limits

All four pilots use rank 64, LoRA rank 8, 256-pixel images, 10 DDIM steps,
and guidance 7.5. The learning rate, preservation weight (λ), and update count
vary as shown below. Evaluation pairs
the original and adapted student using the same prompt and initial noise, with
two samples per held-out prompt. The intervals in this table are the original
reports' 2,000-replicate prompt-bootstrap intervals.

| Pilot | Learning rate / λ / updates | Mean PickScore gain over original | 95% interval | Win fraction | Outside-subspace squared drift |
|---|---|---:|---|---:|---:|
| [A: initial](../results/training-artifacts/generated-pilot/summary.md) | `1e-4` / `1` / 100 | −0.0678 | [−0.1842, +0.0361] | 42% | 38.4527 |
| [B: lower learning rate](../results/training-artifacts/generated-pilot-lr1e-5/summary.md) | `1e-5` / `1` / 100 | +0.0052 | [−0.0240, +0.0336] | 46% | 8.5896 |
| [C: lower preservation weight](../results/training-artifacts/generated-pilot-lr1e-5-pres1e-2/summary.md) | `1e-5` / `0.01` / 100 | +0.0280 | [−0.0136, +0.0764] | 55% | 8.1363 |
| [D: longer training](../results/training-artifacts/generated-pilot-lr1e-5-pres1e-2-u1000/summary.md) | `1e-5` / `0.01` / 1,000 | +0.0283 | [−0.0277, +0.0858] | 52% | 15.9802 |

None of the four gain intervals excludes zero; these intervals are comparisons
against each run's original student, not tests of differences between variants.
In a separate paired analysis of C and D with 20,000
bootstrap replicates, the change from 100 to 1,000 updates is **+0.00026**, with
95% interval **[-0.04560, +0.04608]**. Outside-subspace drift increases by
**7.8439**, with interval **[5.7866, 9.9554]**. These are separately trained runs,
not snapshots of one identical numerical trajectory. The evidence supports
more drift without a clear reward benefit from the longer run.

[Paired comparison data](../results/training-artifacts/analysis-100-vs-1000/paired-comparison.json)
contains the pairing checks, source hashes, intervals, and per-prompt results.

![100 versus 1,000 updates](../results/training-artifacts/analysis-100-vs-1000/comparison.png)

The [SFT evaluation](../results/training-artifacts/sft-pickscore-evaluation/report.json)
has a mean gain of **+0.3505**, with 95% interval **[+0.2138, +0.4961]**, on 50
prompts and four paired samples per prompt. However, it uses **512-pixel/30-step
generation and standard PIL reward preprocessing**. The subspace runs use
256-pixel/10-step generation and differentiable tensor preprocessing. These
numbers therefore cannot rank the methods in a controlled comparison. PickScore
is an automated reward, and these reused development prompts are not a final,
untouched test set. The intervals do not measure variation across training runs.

## Where to look

| Review question | Evidence or code |
|---|---|
| Did training finish, and what settings were used? | [1,000-update summary](../results/training-artifacts/generated-pilot-lr1e-5-pres1e-2-u1000/summary.json), [actual training config](../results/training-artifacts/generated-pilot-lr1e-5-pres1e-2-u1000/train-config.json) |
| What happened throughout training? | [Curves](../results/training-artifacts/generated-pilot-lr1e-5-pres1e-2-u1000/diagnostics/training-curves.png), [training CSV](../results/training-artifacts/generated-pilot-lr1e-5-pres1e-2-u1000/training.csv), [raw JSONL](../results/training-artifacts/generated-pilot-lr1e-5-pres1e-2-u1000/train.jsonl) |
| Which held-out prompts improved? | [Evaluation records](../results/training-artifacts/generated-pilot-lr1e-5-pres1e-2-u1000/evaluation.jsonl), [paired changes](../results/training-artifacts/analysis-100-vs-1000/paired-comparison.json) |
| What do the images look like? | [Side-by-side preview sheet](../results/training-artifacts/analysis-100-vs-1000/preview-comparison.png), [original previews](../results/training-artifacts/generated-pilot-lr1e-5-pres1e-2-u1000/preview/) |
| Are the loss gradients balanced? | [Final-checkpoint probe](../results/training-artifacts/generated-pilot-lr1e-5-pres1e-2-u1000/diagnostics/probe-checkpoint-001000/report.json), [clipping analysis](../results/training-artifacts/method-audit/clipping-evidence.json) |
| Does the objective guarantee a reward gain? | [Constructed synthetic checks](../results/training-artifacts/method-audit/synthetic-results.json), [runnable synthetic script](../scripts/synthetic_transport_probe.py) |
| How are geometry, sampling, and optimization implemented? | [Comparison geometry](../distillation/comparisons.py), [transport and preservation](../distillation/transport.py), [models and differentiable sampling](../distillation/models.py), [training loop](../distillation/train.py) |
| What was changed for cluster execution? | [Staged workflow](CLUSTER_SETUP.md), [cluster scripts](../cluster/), [mixed-precision update helper](../distillation/precision.py), [tests](../tests/) |

## Findings to investigate

- **Clipping is frequent:** 962 of 1,000 updates exceed the norm limit of 1.0;
  the median pre-clipping norm is about 13.10. This alone does not establish
  exploding gradients or a clipping bug. It also does not mean the Adam update
  is equivalent to lowering the learning rate by the same factor.
- **Scalar loss balance is insufficient:** at the final checkpoint, weighted
  preservation-to-transport parameter-gradient norm ratios are approximately
  6.49, 3.14, 6.18, and 0.88 across four probed prompts. Those four prompts do not
  represent every training update. Changing the clip limit would not rebalance
  the two components within an update.
- **The checked replays agree:** all four probe prompts reproduce cached
  features exactly at zero LoRA and at the saved checkpoint; preservation
  gradients are zero at zero LoRA. This supports the tested replay path without
  proving every part of the method correct.
- **The objective has no general reward-improvement guarantee:** the synthetic
  cosine-reward construction gives zero transport loss even when the student's
  reward is below the teacher's. A separate coupled-generator example shows that
  gradients orthogonal in feature space can oppose each other in parameter
  space. These are constructed examples, not evidence that either mechanism
  caused the real pilot's small gain.

Proposed next experiments, **not yet run**: evaluate original/SFT/subspace with
one shared sampler and scorer; test whether a few fixed prompts/noises can be
fit; compare transport-only, preservation-weight, and full-feature-transport
ablations while measuring component gradients. A matched comparison and these
small checks should inform whether to spend more compute on a larger run.

## Reproduce the analyses without a GPU

Use Python 3.10+ with NumPy, matplotlib, Pillow, PyTorch, and `geomloss==0.2.6`.
The repository requirements also contain the packages for GPU training. From
the repository root:

```bash
python scripts/compare_training_runs.py
python scripts/synthetic_transport_probe.py
```

These scripts read the bundled records or use constructed CPU tensors. They do
not download model weights or train an image generator. New outputs go under
ignored `output/review-reproduced/`; published evidence stays unchanged. Existing
outputs are protected against accidental overwrite. Numerical comparisons can
be reproduced; plot bytes and environment/path metadata may vary by machine.

## Collection status and publication scope

The [artifact index and per-collection manifests](../results/training-artifacts/README.md)
record the exact publication scope. The [collection receipt](../results/training-artifacts/collection-summary.json) records the latest completed download with
**4,819 files, zero collection errors, and zero local verification failures**.
Verification checked regular-file types and sizes against the remote inventory;
it did not compute remote content hashes. The collection selected final
checkpoints, not every historical checkpoint.

| Run | Recorded completion | Available compact evidence |
|---|---|---|
| A: `generated-pilot` | 100 updates; evaluation and report complete | [Summary](../results/training-artifacts/generated-pilot/summary.json), [file inventory](../results/training-artifacts/generated-pilot/manifest.json) |
| B: `generated-pilot-lr1e-5` | 100 updates; evaluation and report complete | [Summary](../results/training-artifacts/generated-pilot-lr1e-5/summary.json), [file inventory](../results/training-artifacts/generated-pilot-lr1e-5/manifest.json) |
| C: `generated-pilot-lr1e-5-pres1e-2` | 100 updates; evaluation and report complete | [Summary](../results/training-artifacts/generated-pilot-lr1e-5-pres1e-2/summary.json), [file inventory](../results/training-artifacts/generated-pilot-lr1e-5-pres1e-2/manifest.json) |
| D: `generated-pilot-lr1e-5-pres1e-2-u1000` | 1,000 updates; evaluation and report complete | [Summary](../results/training-artifacts/generated-pilot-lr1e-5-pres1e-2-u1000/summary.json), [file inventory](../results/training-artifacts/generated-pilot-lr1e-5-pres1e-2-u1000/manifest.json) |
| `generated-smoke` | 2 updates; evaluation and report complete | [Summary](../results/training-artifacts/generated-smoke/summary.json), [file inventory](../results/training-artifacts/generated-smoke/manifest.json) |

All five runs now have local geometry tensors, comparison-feature banks, final
LoRA and optimizer checkpoints, saved configs, environment records, data
provenance, and stage logs. The compact reports, configs, logs, manifests, and
previews are published here. The smoke run uses only 64 training and eight
held-out prompts; it checks execution and is not included in the pilot table.

Some materials remain outside this Git bundle:

- Downloaded geometry tensors, feature banks, model/optimizer checkpoints, and
  cached training images are retained locally and excluded from Git. Replaying
  a checkpoint requires these large artifacts and the pinned model cache.
- SFT training metadata and scoring results are included, but the SFT training
  and image-scoring source from the separate parent project, adapters, and full
  validation image caches are not bundled here. The comparison script here
  reproduces the subspace-run analysis; it does not rerun SFT or rescore images.
- The branch captures the current code after debugging. It is not a verified
  record of the exact Git commit on the cluster at each historical training run.

Large weights and image caches should be shared through an accessible archive
with checksums; keep the compact reports in Git. The
[collection instructions](CLUSTER_SETUP.md#collect-artifacts-from-a-local-terminal)
remain available for future runs. Collection copies run-directory data files but
does not automatically fetch external images named inside their manifests.
