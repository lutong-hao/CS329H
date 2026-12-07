# Diffusion DPO: completed 1,000-prompt experiment

The 250-update DPO run is complete. Its mean development PickScore gain is **+0.01382**, with a 95% prompt-bootstrap interval **[+0.00119, +0.02588]**. This is a small positive effect for this adapter and development set. The direct comparison with selective OT does not resolve which method improves reward more.

This collection supplements the earlier [training snapshot](../public1k-debug-2026-12-03/README.md) with the completed checkpoint-250 evaluation, matching-hardware OT reference, training audit, plots, and compact records. Images, weights, optimizer states, tensor caches, and private connection details are excluded.

## Configuration and data

| Item | Recorded configuration |
|---|---|
| Base generator/reference | Pinned Stable Diffusion 1.5; frozen original base is the DPO reference |
| Adaptation | Attention LoRA rank 8; 1,594,368 trainable parameters |
| Data | 1,000 training prompts; 29,773 unique decoded SDXL-family images |
| Preferences | 14,970 seeded cover pairs, ranked by cached PickScore under the matched 256px policy |
| Coverage | Every training image used; 167 additional appearances cover odd-sized banks |
| Weighting | Mean over pairs within each prompt, then mean over four prompts per update |
| Budget | 250 updates × 4 prompt groups = exactly one shuffled epoch |
| DPO logit | `-0.5 * 5000 * ((MSE_w-MSE_l)-(MSE_ref_w-MSE_ref_l))`; mean epsilon MSE |
| Optimizer | AdamW; constant learning rate `1e-5`; weight decay 0; clip threshold 1 |
| Numerics | Strict FP32; frozen FP32 VAE; activation checkpointing during training |
| Evaluation generation | 256×256; DDIM 10 steps; guidance 7.5; matched prompts and initial noise |
| Checkpoints | Metadata for updates 10, 200, 250; final comparison uses update 250 |

Training samples a fresh VAE posterior per image, with shared diffusion noise and timestep within a pair. It uses conditional denoising without CFG during DPO training. SD1.5 anchor images used for OT geometry are not DPO preference targets. Equal source-image coverage does not make the objectives or computation identical. The SDXL family includes beta models, not exclusively SDXL 1.0.

See [configuration](training/dpo-config.json), [pair provenance](training/preference-provenance.json), [preferences](training/preferences.jsonl.gz), and [all 250 training updates](training/train.jsonl). The training snapshot's `ready_for_evaluation` status predates the completed evaluation included here; training is complete.

## Matched final evaluation

Both adapters were evaluated on **200 reused development prompts × 4 samples**, on A6000 hardware with the same generation/scoring protocol. Original SD1.5 scores match exactly across all 800 paired samples. An earlier H200/A6000 comparison failed baseline agreement, so the OT reference was rerun on A6000.

| Metric | DPO, update 250 | OT, preservation 0.01, update 250 |
|---|---:|---:|
| Mean original PickScore | 17.29138 | 17.29138 |
| Mean adapted PickScore | 17.30520 | 17.30392 |
| Mean gain [95% CI] | +0.01382 [0.00119, 0.02588] | +0.01254 [-0.00105, 0.02578] |
| Sample win fraction [95% CI] | 51.375% [47.875%, 54.625%] | 51.375% [48.125%, 54.500%] |
| Outside-subspace squared feature drift | 8.78397 | 9.98651 |

The paired **DPO minus OT** reward difference is **+0.00128 [-0.01260, +0.01487]**. It includes zero. DPO has lower measured outside-subspace drift here; the exploratory paired difference is -1.20255 [-1.84921, -0.58240]. Secondary intervals are not adjusted for multiple metrics. Feature drift is a preservation proxy, not a validated visual-style measure.

![Matched final reward and drift](plots/matched-reward-drift.png)

[PDF](plots/matched-reward-drift.pdf) · [full summary](analysis/dpo250-evaluation-summary.json) · [paired comparison](analysis/matched-comparison.json) · [DPO report](evaluation-dpo-250/evaluation-report.json) · [OT reference report](reference-ot-250-a6000/evaluation-report.json)

Full per-prompt records retain all four sample seeds/scores and diagnostics: [DPO JSONL](evaluation-dpo-250/evaluation.jsonl.gz) and [OT JSONL](reference-ot-250-a6000/evaluation.jsonl.gz).

## Why the gain remains modest

The [training audit](analysis/learning-signal-audit.json) verifies one epoch, correctly ordered labels, and uniform timestep coverage from 0–999. Mean online loss was 0.68185 versus base-policy `log(2) = 0.69315`; mean online implicit preference accuracy was 54.76%. Median label margin was 0.658 PickScore points, and 8.61% were below 0.1, so near-ties do not dominate. All 250 raw gradient norms exceeded the clip threshold; the median was 17.69. This alone does not establish optimizer failure or explain the small gain.

![Online DPO learning signals](plots/dpo-learning-signal.png)

[PDF](plots/dpo-learning-signal.pdf). These are pre-update measurements on changing prompts/noise, not final-checkpoint training accuracy or generated-image win rates. The audit's input hashes refer to the earlier `public1k-debug-2026-12-03` public snapshot and remain intact here.

Source inspection found no sign, reference, pair-noise, or averaging defect. Plausible limitations include one-pass exposure, restricted LoRA capacity, low resolution, and transfer from cached SDXL images to SD1.5 sampling. Their causal contributions remain untested. The original [Diffusion-DPO paper](https://arxiv.org/html/2311.12908) used much larger effective batches/data exposure; beta 5000 was also used for its SD1.5 PickScore-feedback experiment. Its [implementation](https://github.com/SalesforceAIResearch/DiffusionDPO) trains the full UNet, defaults to 512px for SD1.5, and includes caption dropout. These differences do not establish which setting caused the weak gain.

**Next diagnostic:** a read-only checkpoint-250 probe on 32 training and 32 development prompts, four cover pairs each, and eight fixed stratified timestep/noise draws per pair. It separates stochastic loss from averaged-logit preference accuracy. It was still in progress when this package was prepared; no probe result or convergence claim is included. See [probe documentation](../../docs/DPO_PROBE.md) and [verification/reproduction](VALIDATION.md).

## Limits and provenance

PickScore supplies both training labels and the main evaluator. Development prompts were reused, and intervals are conditional on one training seed. This is not an independent reward evaluation, human study, or untouched final test. Intervals use 2,000 paired prompt-bootstrap replicates; 800 images are not treated as 800 independent prompts. Plots show final checkpoints rather than an evenly sampled training trajectory. Earlier checkpoint evidence remains in the linked snapshot.

Numeric experiment fields were checked for preservation during privacy redaction. **Original integrity receipts identify original private bytes; they do not authenticate edited public JSON.** Use [manifest.json](manifest.json) for public compressed/decompressed hashes and separate original/snapshot hashes. Configurations contain portable placeholders and are evidence, not directly runnable replacements.
