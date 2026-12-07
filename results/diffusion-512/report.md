# Independent preference evaluation at checkpoint 150

All three OT runs gained on average under both evaluators. Higher-learning-rate OT and stronger-preservation OT also beat SD1.5 on a majority of images under HPSv3, with their 95% win-rate intervals above 50%. The original OT run's HPSv3 mean gain was positive, while its win-rate interval included 50%. Both DPO schedules had HPSv3 mean-gain intervals that included zero.

Each method is compared with original SD1.5 on 187 held-out prompts and four matched seeds per prompt. HPSv3 and PickScore saw the same 512 × 512 RGB PNGs. Each raw-score gain is expressed in its own evaluator’s units. Brackets show 95% confidence intervals from 10,000 whole-prompt bootstrap samples.

| Training run and inference schedule | HPSv3 gain | HPSv3 wins | PickScore gain | PickScore wins |
|---|---:|---:|---:|---:|
| Original OT | +0.01605 [+0.00418, +0.02803] | 53.07% [49.33%, 56.82%] | +0.00368 [+0.00292, +0.00442] | 73.40% [69.65%, 77.14%] |
| OT · learning rate 2e-5 | +0.01710 [+0.00549, +0.02885] | 56.95% [53.48%, 60.56%] | +0.00549 [+0.00448, +0.00647] | 75.94% [72.86%, 79.01%] |
| OT · preservation 0.02 | +0.01516 [+0.00462, +0.02602] | 56.55% [53.07%, 60.16%] | +0.00266 [+0.00212, +0.00320] | 69.05% [65.51%, 72.46%] |
| DPO · last 2 steps | +0.00273 [-0.00638, +0.01189] | 50.27% [46.93%, 53.61%] | -0.00003 [-0.00071, +0.00056] | 51.60% [48.13%, 55.08%] |
| DPO · all 10 steps | +0.02122 [-0.00838, +0.05179] | 52.27% [48.53%, 56.02%] | +0.00892 [+0.00302, +0.01503] | 58.16% [54.55%, 61.76%] |

## Effect of saving the images as PNGs

Both PickScore measurements use the same scorer, prompts and seeds. The original evaluation scored floating-point outputs before image export. HPSv3 used the authors’ standard image-file input.

| Method | PickScore wins before export | PickScore wins on PNG | Difference |
|---|---:|---:|---:|
| Original OT | 93.98% | 73.40% | -20.59 pp |
| OT · learning rate 2e-5 | 92.65% | 75.94% | -16.71 pp |
| OT · preservation 0.02 | 92.78% | 69.05% | -23.73 pp |
| DPO · last 2 steps | 63.44% | 51.60% | -11.83 pp |
| DPO · all 10 steps | 58.02% | 58.16% | +0.13 pp |

## Interpretation of this comparison

For original OT, PickScore preferred the adapted model on 93.98% of floating-point outputs, 73.40% of the corresponding PNGs, and HPSv3 preferred it on 53.07% of those PNGs. For higher-learning-rate OT, the two scorers picked the same winner on 410 of the 748 PNG pairs (54.81%).

In a direct comparison with both adapters active for the final two denoising steps, original OT exceeded DPO by +0.01332 mean HPSv3 score (95% interval +0.00072 to +0.02571). When comparing the higher learning rate to original OT, the mean HPSv3 difference was +0.00105 (95% interval −0.01074 to +0.01250).

HPSv3 is an independent learned evaluator. Human judgments were not collected for this experiment. The 13 excluded held-out prompt IDs are listed in the JSON report. All methods share the remaining cohort. The reported confidence intervals are unadjusted for multiple comparisons.

The primary OT–DPO comparison applies LoRA only on denoising steps 9 and 10 for both. The all-step DPO row uses the same DPO weights with LoRA enabled on all ten steps. Reordered batches and repeated identical calibration images produced identical HPSv3 scores.

[HPSv3 official implementation](https://github.com/MizzenAI/HPSv3) · [Official model weights](https://huggingface.co/MizzenAI/HPSv3)
