# Matched 10k Diffusion DPO with PickScore labels

This baseline uses the same saved public SDXL-family pairs as the two
[subspace runs](PUBLIC_10K_NEXT.md), with **PickScore AI preferences**, matching
the earlier DPO baseline. Human labels remain in the source manifest but do not
choose DPO winners in this experiment. No new images or model downloads are
required when the shared input bank and model cache are complete.

## Comparison contract

| Setting | Subspace matching | Diffusion DPO |
|---|---|---|
| Frozen input bank | Same 10,000 training / 500 development prompt-pairs | Same bank and hashes |
| Base model and adapters | Pinned SD1.5; fresh UNet LoRA rank 8 | Same base, modules, rank and initialization seed |
| Student training resolution | 256 × 256 generated images | 256 × 256 teacher images encoded by the VAE |
| Update exposure | Eight prompts/update, four generated students per prompt | Eight preference pairs/update, one pair per microbatch |
| Budget and prompt order | 1,250 updates, one shuffled epoch | Same budget and shuffled prompt schedule |
| Optimizer | AdamW, no weight decay, lr 1e-5, clipping 1 | Same; DPO beta 5000 |
| Computation | Strict fp32 and activation checkpointing | Same numerical policy |
| Evaluation | 500 development prompts × four samples | Same prompts, seeds, scorer and original baseline |
| Evaluation generation | 256 × 256, DDIM 10, CFG 7.5 | Identical shared sampler |

The new workflow refuses to silently drop tied PickScore pairs: if fewer than
10,000 training pairs have a strict PickScore winner, preparation records the
ties and the batch job stops before training. Review that outcome before
changing the comparison population. Held-out scores never define preferences.

Eight pairs/update means **16 teacher images** for DPO, versus **32 generated
student images** across eight OT objectives. This matches pair exposure and
updates, not GPU time or training FLOPs. DPO samples one DDPM timestep per pair;
it does not backpropagate through the ten-step generation trajectory. Record
measured training time and peak memory as well as quality.

Resolution matching does not make the teacher preprocessing identical. DPO
uses bilinear-antialias shorter-edge resize and center crop to 256 for VAE
encoding. Existing OT teacher features use the native cached images through
PickScore's bicubic resize/crop. Neither this launcher nor the DPO preparation
changes those cached images, features or geometry. A common 256px teacher
preprocessing ablation would require a separate feature/geometry bank.

The DPO loss follows the [official implementation](https://github.com/SalesforceAIResearch/DiffusionDPO/blob/main/train.py):
mean epsilon-MSE, a frozen original-model reference, shared winner/loser
forward noise and timestep, and `-beta/2` logit scaling. Beta 5000 is a starting
setting, not a tuned optimum at 256px. This is a matched SD1.5 experiment;
it is not a replication of the paper's higher-resolution SDXL benchmark.
DPO does not use H_c or preservation in its training loss. The completed
shared geometry supplies verified score caches and matching/drift evaluation.

## Transfer and launch

Finish any running jobs that read this source tree before transferring code.
Use the source-only transfer in [PUBLIC_10K_NEXT.md](PUBLIC_10K_NEXT.md#1-transfer-the-updated-code-from-your-computer).
It includes the new launcher and core changes; retain the cluster's data,
outputs, model caches and environment. The following commands run from the
repository in an authenticated cluster terminal, with your existing
`PICK_ACCOUNT` and `PICK_PARTITION` exports.

First finish and inspect the shared input stage:

```bash
bash cluster/public10k.sh inspect
```

Require `ready_for_training`, the completed data audit and
`output/public10k-inputs-fp32/geometry.complete`. The DPO helper also checks
the exact quotas, resolution, precision, sampling protocol and audit.
It never creates a second data selection or queues OT training.

Run a **20-update DPO benchmark**:

```bash
bash cluster/public10k_dpo.sh benchmark
```

The saved total budget remains 1,250 updates. The job prepares training-only
PickScore preferences, trains through update 20, and saves adapter, Adam,
scaler, RNG and prompt-schedule state. No final evaluation is run at this stage.
The four-hour allocation is a time limit, not an estimated runtime.

Inspect the benchmark:

```bash
bash cluster/public10k_dpo.sh inspect
```

Expect `benchmark_complete`, 20 successful updates, 10,000 eligible pairs,
finite losses and a resumable `checkpoint-000020`. The inspector reports recent
seconds/update and estimated remaining training time; the estimate excludes
queueing and evaluation. The initial policy equals the reference, so its first
microbatch logits should be near zero and loss near `log(2)`. The first logged
accumulated update also precedes the first optimizer step.

Before claiming identical initialization, compare the saved tensor identities
after both OT benchmarks and the DPO benchmark have created their initial states:

```bash
.venv/bin/python - <<'PY'
from pathlib import Path
import torch
from distillation.controlled_diagnostic import adapter_sha256
names = ('public10k-matching-g10-lr1e-5-fp32',
         'public10k-pres1e-3-g10-lr1e-5-fp32',
         'public10k-dpo-pickscore-beta5000-lr1e-5-fp32')
hashes = []
for name in names:
    state = torch.load(Path('output') / name / 'initial-training-state.pt',
                       map_location='cpu', weights_only=True)
    identity = adapter_sha256(state['adapter'])
    hashes.append(identity)
    print(name, identity)
print('Identical initial adapters:', len(set(hashes)) == 1)
PY
```

After reviewing the benchmark, continue from its exact checkpoint:

```bash
bash cluster/public10k_dpo.sh train
```

This resumes to **1,250 total updates**, then runs matched evaluation. The
default allocation is 24 hours; override `PICK_DPO_WALLTIME` after measuring
the benchmark if needed. Periodic resumable checkpoints are saved every 50
updates. Keep them on the cluster. A rerun restores the latest complete
checkpoint; it does not repeat the first 20 accepted updates. Interrupted
post-checkpoint logs and incomplete evaluation directories are preserved.

The default output is:

```text
output/public10k-dpo-pickscore-beta5000-lr1e-5-fp32
```

`PICK_DPO_BETA` and `PICK_DPO_LEARNING_RATE` select a new configuration and
default output name. Do not alter them between benchmark and continuation.
The main comparison uses the default learning rate shared by the OT runs.
`PICK_PUBLIC10K_SOURCE` and `PICK_PUBLIC10K_DPO` may override source/output
with absolute paths. Existing incompatible settings are rejected.

## Compare the completed adapters

When DPO and both OT evaluations finish, compute paired prompt differences:

```bash
for method in matching pres1e-3; do
  .venv/bin/python -m distillation.compare_evaluations \
    --current output/public10k-dpo-pickscore-beta5000-lr1e-5-fp32 \
    --source "output/public10k-$method-g10-lr1e-5-fp32" \
    --output "output/public10k-dpo-vs-$method.json"
done
```

The comparison verifies evaluation settings, frozen input hashes, prompt IDs,
sample seeds and original baseline agreement before publishing differences.
Positive `current_minus_source` means DPO scored higher than that OT run.
Output filenames must be fresh so a prior comparison is not overwritten.
If OT diagnostics selected a different backward length or learning rate,
substitute those actual completed output paths and disclose the settings.

Report both methods' gain versus original SD1.5 and the paired DPO-minus-OT
difference, with prompt-bootstrap confidence intervals. PickScore supplies
supervision and evaluation here, so its gain is not independent validation or
a human preference result. These 500 prompts are development data; one training
seed and one epoch do not establish either method's best attainable quality.
