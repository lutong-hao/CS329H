# Same-image comparison: preservation 0.01, preservation 0.005, and Diffusion DPO

For the benchmark-before-budget workflow, including checkpoint evaluation timing
and the three-method reward–drift plots, follow
[Three-method timing and plots](THREE_ARM_TIMING_AND_PLOTS.md).

The two selective OT runs use preservation weights **0.01** and **0.005**.
One Diffusion DPO baseline can be compared against both: DPO has no preservation
weight. All three start from the same pinned original SD1.5 and LoRA
initialization, without loading another method's trained adapter.

## How many DPO pairs?

Match the **5,000 training prompts and their actual SDXL image pool**, rather
than setting the number of pairs to 5,000. Each OT prompt uses all its valid
teacher images. For DPO, deterministically shuffle those same images and pair
adjacent entries within the prompt. When the count is odd, pair the last image
with the first one, so no image is omitted. Higher frozen PickScore wins.

```text
For prompt c with m_c images:
    DPO pair count = ceil(m_c / 2)
Total pairs = sum over the 5,000 training prompts of ceil(m_c / 2)
```

| Quantity | Current metadata plan, before image decoding |
|---|---:|
| Training prompts | 5,000 |
| Unique SDXL training images | 148,993 |
| Images per prompt | 23–32 |
| DPO pairs | **74,933** |
| Prompts with odd image count | 873 |
| Image appearances in DPO pairs | 149,866 |
| Repeated appearances to cover odd banks | 873 (0.586% of unique image count) |

With exactly 32 images on every prompt, this would be **80,000 pairs**.
The final number is recomputed from the decoded, deduplicated shared bank.
Both methods use that same final bank, with no silent prompt/image removal
from DPO. The default preset allows 16–32 images per prompt after validation.
The approved [minimum-14 recovery](PUBLIC_5K_64_ANCHORS.md#approved-minimum-14-recovery)
keeps the original prompts and duplicate policy while allowing 14–32 images.
For that profile, both OT and DPO consume the same recovered manifest and
recompute their actual image/pair counts. The table remains a metadata-plan
estimate, not a post-filtering count.

This is a fixed cover of the image pool, not all possible combinations.
The current plan has 2,168,528 possible unordered within-prompt pairs; enumerating
them would reuse the same images extensively and substantially increase work.
The cover uses every image at least once and adds only the minimum necessary
repeat for odd counts. The repeated image is chosen by the seeded permutation,
not its reward rank. A fixed pairing also makes exact resume and exposure
accounting straightforward.

Pairs are newly formed **AI-labeled comparisons**, not the dataset's original
human comparisons. Pair membership is seeded independently of reward ranking;
PickScore determines the winner. If a proposed pair is tied, a deterministic
reshuffle tries another complete cover. Failure to find a strict cover stops
preparation with the affected prompt; it never drops that prompt or labels a
tie as a winner. Development scores do not define training labels.

The generated original SD1.5 images used to build the 64-anchor geometry are
not added to DPO's target bank. They are algorithm-specific geometry work;
DPO instead uses the frozen original model as its denoising reference. Report
geometry generation and training costs separately when comparing efficiency.

## Match prompts and images per update

All three runs use **625 optimizer updates with eight prompts per update**,
one shuffled epoch over the same 5,000 prompts. For DPO, each sampled prompt
contributes all its prepared pairs, approximately 15 pairs per prompt and
120 pairs per update under this plan.

```text
DPO update loss = mean over 8 prompts [mean over that prompt's DPO pairs loss]
```

This preserves equal prompt weight despite different image counts. Processing
only eight pairs per update for 625 updates would use 5,000 pairs—far less of
the image pool than OT—and is not this baseline. Pairs are processed in small
microbatches; approximately 120 pairs do not need to fit into GPU memory
simultaneously.

Both methods expose the same external teacher image pool. Their losses and
computation differ: DPO trains from a sampled DDPM timestep per preference
pair; OT differentiates through generated images. Thus equal data exposure
and update counts do not imply equal FLOPs or walltime. The implementation
retains the [official Diffusion DPO objective](https://github.com/SalesforceAIResearch/DiffusionDPO/blob/main/train.py):
winner/loser epsilon-MSE differences relative to a frozen original model,
shared pair noise and timestep, and `-beta/2` logit scaling.

## Match resolution and evaluation

The new default profile uses `teacher_image_policy=student_resolution`:

| Setting | Both OT arms | Diffusion DPO |
|---|---|---|
| Source SDXL images and split | Same decoded bank | Same decoded bank |
| Teacher input pixels | Shared EXIF/RGB, bilinear-antialias resize and center crop to **256×256** | Identical shared function and pixels |
| Teacher supervision | PickScore features/gradients from those pixels | PickScore winners from the same frozen score bank; VAE encoding of those pixels |
| Student model | Pinned SD1.5, fresh UNet LoRA rank 8 | Same |
| Student training resolution | **256×256** | **256×256** |
| Precision / optimizer | Strict FP32, AdamW, lr **1e-5**, clipping **1** | Same |
| Updates / prompt accumulation | **625 / 8** | Same |
| Saved checkpoints | **200, 400, 600, 625**, plus benchmark 20 | Same |
| Development evaluation | **500 prompts × 4 samples** | Same prompts and generation seeds |
| Evaluation generation | **256×256, DDIM 10, CFG 7.5** | Identical shared sampler |

PickScore still applies its normal encoder preprocessing after the shared
256px crop, and DPO still uses its VAE and DDPM loss. These are different
learning objectives, not interchangeable losses. DPO's initial beta is
**5000**, matching the earlier baseline; it is not a tuned optimum. Changing
beta uses a separate output and the same data. A single baseline is sufficient
for the initial comparison, but it does not establish either method's best
achievable result.

**The common teacher crop requires fresh geometry.** Default outputs include
`-256` to keep them separate from earlier native-image geometry and adapters.
The downloaded JPEG bank and model cache are reused; original JPEGs are not
overwritten. The frozen original-anchor cache is rebuilt under the new
geometry protocol. Do not transfer files over source code used by active jobs.

For explicitly retaining the earlier teacher preprocessing, set
`PICK_PUBLIC5K_TEACHER_POLICY=native` consistently for both launchers. That
retains the earlier directories and geometry, but matches only the student
training/evaluation resolution; it is not the stricter common-teacher-pixel
comparison described above.

## Cluster workflow

For the completed-download recovery, first follow the minimum-14 instructions
in [the 5k run guide](PUBLIC_5K_64_ANCHORS.md#approved-minimum-14-recovery).
Keep `PICK_PUBLIC5K_MIN_TEACHER_IMAGES=14` and, on an advertising cluster,
`PICK_PUBLIC5K_GPU_TYPE=h200nvl` set consistently for all three runs. The
recovered inputs are `output/public5k64-inputs-256-min14-fp32`; training and
evaluation names below similarly gain `-min14` after `-256`. The metadata plan
and image cache are preserved, while recovered manifests and geometry have
separate outputs. The remaining examples show default minimum-16 paths.

Transfer the updated source code and the existing metadata plan as described
in [the 5k run guide](PUBLIC_5K_64_ANCHORS.md). No image/checkpoint download to
your computer is needed. In an authenticated cluster terminal, from the repo,
with your own account and partition exported:

```bash
# New common-256 profile is the default. This makes the choice explicit.
export PICK_PUBLIC5K_TEACHER_POLICY=student_resolution
bash cluster/public5k64.sh prepare
```

Wait for image preparation and the new geometry to finish, then inspect:

```bash
bash cluster/public5k64.sh inspect
```

Require input status `ready_for_training`, `geometry.complete`, and the
`student_resolution` teacher policy. The input directory is
`output/public5k64-inputs-256-fp32`.

Submit the three 20-update benchmarks:

```bash
bash cluster/public5k64.sh benchmark pres1e-2
bash cluster/public5k64.sh benchmark pres5e-3
bash cluster/public5k64_dpo.sh benchmark
```

The DPO job constructs and verifies training-only cover pairs from the frozen
scores before optimization. `dpo-config.json` and `preference-provenance.json`
record actual prompt counts, pair counts, unique images, repeated appearances,
pairing seed, label source, source preprocessing, and hashes.

Inspect all benchmarks:

```bash
bash cluster/public5k64.sh inspect pres1e-2
bash cluster/public5k64.sh inspect pres5e-3
bash cluster/public5k64_dpo.sh inspect
```

Check that DPO covers all 5,000 prompts and all decoded training images.
Expect about 74,933 pairs, not an enforced hard-coded number: decoding can
change the image count. A complete pair cover and the same image bank are
required. Confirm finite losses, plausible update timings and a verified
checkpoint at update 20. Initial policy/reference denoising differences should
be zero up to numerical precision before the first update; initial DPO loss
is approximately `log(2)`.

For all three recovered minimum-14 runs, obtain a combined runtime report:

```bash
.venv/bin/python cluster/estimate_public5k_runtime.py
```

It uses the measured arithmetic mean update time and saved checkpoint step;
an update-20 checkpoint leaves 605 updates. The combined GPU-hour estimate
requires matching configurations and the same configured data-manifest hash.
Data/geometry preparation, model setup, checkpoint I/O, evaluation and
queueing are additional. Measure on the intended training GPU; there is no
assumed A6000-to-H200 speed multiplier.

Compare saved initialization tensor identities after all benchmarks:

```bash
.venv/bin/python - <<'PY'
from pathlib import Path
import torch
from distillation.controlled_diagnostic import adapter_sha256
names = ('public5k64-pres1e-2-256-fp32', 'public5k64-pres5e-3-256-fp32',
         'public5k64-dpo-cover-beta5000-lr1e-5-256-fp32')
hashes = []
for name in names:
    state = torch.load(Path('output')/name/'initial-training-state.pt',
                       map_location='cpu', weights_only=True)
    value = adapter_sha256(state['adapter'])
    hashes.append(value)
    print(name, value)
print('Same initial adapters:', len(set(hashes)) == 1)
PY
```

After checking timings and selecting suitable walltimes:

```bash
bash cluster/public5k64.sh train pres1e-2
bash cluster/public5k64.sh train pres5e-3
bash cluster/public5k64_dpo.sh train
```

These continue from the benchmark to 625 **total** updates with saved optimizer,
random-generator and prompt-schedule state. DPO training stops at
`ready_for_evaluation`; submit evaluation separately. No job is launched by
preparing this code. Avoid concurrent duplicate submissions to one output.

After training, evaluate saved checkpoints:

```bash
bash cluster/public5k64.sh evaluate pres1e-2
bash cluster/public5k64.sh evaluate pres5e-3
bash cluster/public5k64_dpo.sh evaluate
```

Each writes a separate `trajectory.json`. The DPO trajectory defaults to
`output/public5k64-dpo-cover-beta5000-lr1e-5-256-fp32-checkpoints/trajectory.json`.
The OT trajectories are
`output/public5k64-pres1e-2-256-checkpoints/trajectory.json` and
`output/public5k64-pres5e-3-256-checkpoints/trajectory.json`.

For a paired comparison of the final checkpoints:

```bash
for method in pres1e-2 pres5e-3; do
  .venv/bin/python -m distillation.compare_evaluations \
    --current output/public5k64-dpo-cover-beta5000-lr1e-5-256-fp32-checkpoints/checkpoint-000625 \
    --source "output/public5k64-$method-256-checkpoints/checkpoint-000625" \
    --output "output/public5k64-dpo-vs-$method-final.json"
done
```

The comparison checks common data/geometry hashes, generation settings,
prompt IDs, sample seeds and original baseline scores. Report each method's
gain versus original SD1.5 and the paired DPO-minus-OT difference with
confidence intervals, alongside drift, diversity and compute. These remain
development comparisons using one training seed and PickScore for both
supervision and reward evaluation. Checkpoint/weight/beta selection requires
an untouched final test for a final claim.

`PICK_DPO_BETA` and `PICK_DPO_LEARNING_RATE` select DPO hyperparameters and
corresponding default output names. Keep them unchanged between benchmark,
resume and evaluation. Use `PICK_DPO_WALLTIME`, `PICK_DPO_BENCHMARK_WALLTIME`
and `PICK_DPO_EVAL_WALLTIME` for allocation limits. These are not runtime
estimates; use the measured benchmark. `PICK_PUBLIC5K_DPO` and
`PICK_PUBLIC5K_DPO_EVALUATIONS` can explicitly override absolute output paths.
