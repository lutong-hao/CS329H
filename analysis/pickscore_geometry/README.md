# PickScore geometry and the OT pilots (Ruiyan)

CPU experiments on why selective OT distillation with PickScore barely moves the student:

1. **A.** What PickScore's preference geometry H = E[g gᵀ] looks like.
2. **B, C.** Which transport metric the distillation actually optimizes.
3. **D.** Offline pass/fail gates for a new judge or metric, a list of ideas already shown to fail, and a verification ladder.
4. A re-read of the four OT pilot logs, with suggested pipeline changes (not implemented here).

The CLIP-L reward models (our own judges) are in [`reward_model/`](../../reward_model). Everything here runs on a
laptop CPU in about 10 minutes, from the cached embeddings in `data/`. None of the suggested changes has been run on a GPU.

## Headline

With PickScore, the selective OT loss is close to **one-dimensional score matching**:

- **The per-prompt metric is rank 1.** Every image of a prompt has nearly the same PickScore gradient (≈ T·t(prompt)). So each prompt's H_c is rank 1 (99.9% of its trace), whatever anchors are used.
- **The loss reduces to a score gap.** Matching under H_c is ≈ c·(Δ PickScore)²/k. In the pilots, c·gap²/k predicts the logged transport value of about 0.1, even though the teacher leads by 4.6 PickScore.
- **The matching signal is weak relative to preservation.** The cost is divided by k = 64, while the preservation penalty is an unnormalized sum over the 1,216 off-subspace dimensions. So the matching signal is tiny compared with preservation. On top of that, the feature→LoRA gradient amplification varies by a factor of 10–3,900 between prompts. Together these explain the constant clipping and the ≈0.03 gain better than any single bug.
- **Keep k = 64, but change how the 64 dimensions are weighted.** In an offline test (D below), weighting all 64 directions equally, instead of the rank-1 per-prompt metric, is what makes matching pull the student toward the teacher. In that test, plain PCA directions, chosen with no judge at all, matched the teacher better than PickScore's own top 64 directions did. Neither has been tested on a GPU.

## A. What PickScore's H looks like (`geometry.py`)

![PickScore geometry](figs/pickscore_geometry.png)

- **Energy vs. ranking.** H's top direction carries 80% of the gradient energy and is the mean gradient (cos 0.99999): a shared "quality" ruler. But the ranking comes from the prompt-specific part. Shared direction only: 54.1%. Prompt-specific remainder t − m: 70.1%. Full PickScore: 73.6%. All on 318 Pick-a-Pic validation_unique pairs.
- **Top-64 directions.** Inside its top 64 H directions, PickScore keeps 66.7% accuracy, about 70% of its above-chance accuracy. This is the subspace the distillation uses.
- **Teacher check** (45 prompts × 4 images per method):

  | Comparison | Full PickScore | Shared direction only |
  |---|---|---|
  | SDXL beats SD1.5 | 93% | 77% |
  | SFT beats SD1.5 | 69% | — |

  Mean PickScore: SDXL 22.23, SFT 21.21, SD1.5 20.84.

## B/C. Which metric is the OT actually using? (`transport_metrics.py`)

![Transport metrics](figs/transport_metrics.png)

This uses the repository's own `Transport` (debiased Sinkhorn, ε = 0.05) on real embeddings. U_64 is fit on half the prompts; all numbers are on the held-out 23 prompts × (4 SDXL, 4 SD1.5).

- **B: per-prompt H_c is rank 1** (share of trace on the top eigenvalue):

  | Anchors | Top-eigenvalue share |
  |---|---|
  | 2 teacher images (current cached path) | 99.99% |
  | 4 teacher + 4 student (balanced) | 99.99% |
  | 64 random images | 99.93% |

  The top eigenvector matches the prompt's text embedding (cos 0.977). **More or balanced anchors cannot fix this; it follows from PickScore's form.** Any judge scored as text · image has the same form, for example HPSv2, or PickScore fine-tuned on HPDv3. HPSv3 is built on a vision-language model, so this argument doesn't directly apply to it.
- **C1: the loss is a score gap.** Under the local metric, the loss across prompts correlates 0.98 with (Δ PickScore)² at k = 64, and loss ≈ 0.28·gap²/k.
- **C2: what the descent direction does** (cosine with each target direction, k = 64):

  | Metric | Uphill on PickScore | Toward the teacher's images |
  |---|---|---|
  | Local H_c (current) | 0.92 | 0.03 |
  | Mix 0.5 | 0.92 | 0.04 |
  | Global | 0.86 | 0.05 |
  | Isotropic on U_64 | 0.09 | 0.37 |

  So the current metric pushes the score up rather than pulling the student toward the teacher's images. Only the isotropic-on-U_k metric does the latter.
- **C3: /k weakens matching as k grows.** The local metric's feature-gradient norm is 1.94 at k = 16, 0.75 at k = 64 and 0.48 at k = 128. With a rank-1 metric, dividing by k adds nothing.
- **Images per side (issue 3).** 2-vs-2 and 4-vs-4 give similar losses here (correlation with gap² 0.94 vs 0.98). With a 1-D cost, sample count matters less than Lutong's synthetic diversity check suggests for the full metric.

## D. Offline gates for a judge or metric, before spending GPU time (`judge_gates.py`)

The pass/fail thresholds are fixed in the script and were written before any result was seen. Each candidate is a judge plus the metric the OT uses.

Two kinds of test data:
- **Accuracy:** the 318 Pick-a-Pic validation pairs.
- **Everything else:** held-out comparison prompts, 22–23 per split. U_k is fit on the other prompts.

Each test is run on 3 random prompt splits; the tables give the mean of the per-split medians, and the gate verdicts hold on all 3 splits.

**The gates:**

| Gate | Tests | Pass if |
|---|---|---|
| G1 | Agreement with the human label | ≥ 0.716 (PickScore 0.736 minus 2 points) |
| G2 | SDXL beats SD1.5 for the same prompt | ≥ 90% |
| G3 | Effective rank of the metric actually used | ≥ 2 |
| G4 | Cosine between the OT descent direction and (teacher mean − student) | ≥ 0.20 |
| G5 | Movement test (below) | Closes ≥ 10% of the gap |

**The G5 movement test:**
1. Move the 4 SD1.5 features downhill on the OT loss against 2 SDXL images of the same prompt. Each step is normalized and the steps shrink over time, so the total path is about the median SD1.5–SDXL distance.
2. Measure how much closer the features got to the *other* 2 SDXL images of that prompt. The distance is the energy distance in all 1,024 dimensions.

"Closer to unseen teacher images" is what distillation needs. "PickScore went up" alone is reward ascent.

**Results, k = 64:**

| Candidate | G1 | G2 | G3 rank | G4 | G5 closer | PickScore gain | Passes |
|---|---|---|---|---|---|---|---|
| PickScore, local H_c (current) | 0.736 | 93% | 1.0 | 0.04 | 1.7% | 0.67 | G1 G2 |
| PickScore, global | 0.736 | 93% | 1.4 | 0.05 | 5.2% | 0.49 | G1 G2 |
| PickScore, isotropic on its U_64 | 0.736 | 93% | 64 | 0.39 | 6.6% | 0.66 | G1–G4 |
| PickScore split into 2 heads, local | 0.736 | 93% | 1.3 | 0.05 | 1.1% | 0.67 | G1 G2 |
| PickScore + CLIP-H, one summed score | 0.560 | 79% | 1.0 | 0.03 | 2.4% | 0.94 | none |
| PickScore + CLIP-H, separate heads | 0.560 | 79% | 1.8 | 0.03 | 0.1% | 0.42 | none |
| Reward ascent (climb PickScore, no teacher) | 0.736 | 93% | 1.0 | 0.09 | **−78%** | **18.5** | G1 G2 |
| Isotropic, 64 random directions | 0.736 | 93% | 64 | 0.20 | 1.6% | 0.07 | G1–G3 |
| Isotropic, 64 PCA directions | 0.736 | 93% | 64 | 0.56 | 15.6% | 0.77 | all |
| Isotropic, 64 PCA directions of Pick-a-Pic images only | 0.736 | 93% | 64 | 0.54 | 12.7% | 0.77 | all |
| Isotropic, whitened-H basis (VW, from A) | 0.736 | 93% | 64 | 0.56 | 16.1% | 0.61 | all |
| Isotropic, gap-weighted basis (GAP, from A) | 0.736 | 93% | 64 | 0.43 | 9.5% | 2.29 ⚠ | G1–G4 |
| Isotropic, all 1,024 dims (ceiling) | 0.736 | 93% | 1,024 | 0.93 | 30% | 1.10 | all |

The median PickScore gap at the start is 1.12. For reference, simply using the 2 matched teacher images closes 24% of the G5 gap. A flow can do better than that by landing between the teacher images.

What this shows:
- **The current metric matches one number.** It closes ~2% of the gap to unseen teacher images.
- **Weighting the 64 directions equally is what makes the student move toward the teacher.** On the same U_64, cosine with the teacher direction rises from 0.04 to 0.39, at the same PickScore gain.
- **The judge's own 64 directions lose to directions chosen without the judge.** Plain PCA (15.6%) and the whitened-H basis (16.1%) both beat it (6.6%), even PCA fit only on Pick-a-Pic images. The same holds at k = 16 and k = 128 (`results/judge_gates_k16.json`, `_k128.json`).
  - PickScore's directions are prompt-text directions, not the directions in which SDXL and SD1.5 images differ.
  - This weakens the claim that "preference directions beat PCA" for *what to distill* with this judge.
- **Adding judges doesn't add useful directions by itself.**
  - Summing judges into one score keeps the rank at 1.
  - Keeping the judges as separate heads raises the rank to 1.8 but doesn't change the direction under the local metric.
  - A weak judge (plain CLIP-H is at chance on Pick-a-Pic) lowers accuracy, and G1/G2 catch it.
- **The gates catch reward hacking.** Climbing PickScore directly gains +18.5 while moving 78% *further* from the teacher's images.
- **⚠ Gap-weighted basis.** It raises PickScore 2.3 when the teacher only leads by 1.1, while being less close to the teacher than PCA. That pattern looks like reward ascent, so treat it as a warning, not a win.

Limits of this test:
- It moves features, not a generator, so it shows what each loss asks for, not what SD1.5 + LoRA can deliver.
- It uses 22 prompts per split.
- PickScore gain is measured with the judge that defines the geometry, which if anything favors the judge's own basis.
- G5 rewards copying the teacher in every direction. A selective method should also be judged on what it leaves unchanged; that needs a held-out judge and real images, on the GPU.

## Known failures: don't retry these without a new reason

| Idea | Why it fails | Evidence |
|---|---|---|
| More or balanced anchors to fix the rank-1 H_c | The rank comes from PickScore's form, not the sample size | B: 2, 8 and 64 anchors are all ≥ 99.9% rank 1 |
| A better text · image judge (PickScore fine-tuned on HPDv3, HPSv2) | Same form, so it is still rank 1 per prompt | B's argument |
| Summing several judges into one score | The gradient of a sum is still one direction per prompt | D: rank 1.008 |
| Separate judge heads with the local metric | The rank only rises to the number of heads, and the direction is unchanged | D: rank 1.8, cos 0.03 |
| Choosing k by 90% of energy | Gives k = 1, because one shared direction holds 80% | A |
| Small heads on frozen CLIP-L (my earlier judge) | 0.65 accuracy, with one shared direction | [`reward_model/`](../../reward_model) |
| Climbing the judge's score directly (reward fine-tuning) | Score up, images move away from the teacher; the RL-for-diffusion literature calls this reward hacking | D: +18.5 PickScore, −78% |
| Evaluating with the training judge | Circular; HPSv3 is also circular if the judge is trained on HPDv3 | — |

## How to verify a candidate, in order

Each stage is cheaper than the next. Only move on when the current stage passes.

1. **Offline gates (this folder, CPU, minutes).**
   - Run `judge_gates.py`.
   - For a new judge, add its embeddings and heads to it.
2. **Real feature space (CPU, seconds).** Run `inspect_geometry.py` on a run's `geometry.pt`. This checks rank and trace in the pipeline's 1280-d features.
3. **Short GPU diagnostics.** Once a change below is implemented, run Lutong's `controlled_diagnostic.py` next to her `reward-pres0` positive control. Check:
   - the clipped fraction (it should fall well below the pilots' 94–99%)
   - the transport vs. weighted-preservation feature-gradient norms, and the cosine between them
4. **Full run, judged by what it wasn't trained on.**
   - Judges: if training uses PickScore geometry, report HPSv2 or ImageReward, plus GenEval for counting and position.
   - Preservation: distance to the original student on held-out prompts.
   - Human check: a side-by-side check on about 50 prompts.
   - Baselines: compare with SFT and reward fine-tuning at the **same** resolution and step count.

## The four OT pilots, re-read (`pilot_logs.py`)

| Run | Transport | Weighted preservation | Grad norm (median / p99) | Clipped | Teacher − student PickScore | Gain, first → last quarter |
|---|---|---|---|---|---|---|
| lr 1e-4, pres 1 | 0.109 | 29.7 | 1,763 / 76,626 | 99% | 4.63 | +0.025 → −0.008 |
| lr 1e-5, pres 1 | 0.102 | 6.50 | 1,099 / 16,836 | 99% | 4.63 | +0.040 → −0.007 |
| lr 1e-5, pres 0.01 | 0.101 | 0.058 | 13.8 / 378 | 94% | 4.63 | +0.049 → +0.070 |
| same, 1,000 updates | 0.107 | 0.114 | 13.1 / 1,153 | 96% | 4.44 | +0.001 → +0.022 |

The probe in `method-audit/clipping-evidence.json` shows the transport *feature* gradient is steady (0.07–0.09). The *LoRA* gradient it produces ranges from 0.8 to 274, an amplification of 10× to 3,900× depending on prompt and seed.

The pilots also sample SD1.5 at 256 px with 10 steps, which is out of distribution for SD1.5. The SFT result (+0.35) used 512 px with 30 steps, so the two are not a controlled comparison.

## Suggested pipeline changes (not implemented here)

Each targets one issue raised on Slack. The transport-side ones are what experiments B–D test offline.

| Issue | Change | Why |
|---|---|---|
| 4: rank-1 H_c | Make the cost isotropic on U_k (or use the global, prompt-averaged H_c) | Local H_c matches one number per prompt; isotropic is the only metric that pulls images toward the teacher (C2, D) |
| 2: preservation vs. matching | Drop the /k on the transport cost; report preservation divided by d − k (1,216) | /k only shrinks a rank-1 cost (C3); dividing preservation is a reparameterization that makes weights comparable |
| 1: constant clipping | Clip each prompt's LoRA gradient before summing over prompts (gradient accumulation) | Feature→LoRA amplification varies 10–3,900× by prompt, so one prompt dominates the clipped update |
| 3: few images | Use 4 student images per prompt; group several Pick-a-Pic pairs per prompt for more teacher images | The cached path gives 2 teacher images per prompt |

Log the transport and preservation feature-gradient norms in `train.jsonl` to check the balance directly rather than from loss ratios.
`inspect_geometry.py` checks the rank-1 claim on a real run's `geometry.pt`.

## Caveats

- **Feature space.** The embeddings in `data/` are unit post-projection CLIP-H vectors (1024-d). The pipeline uses 1280-d pooled features before projection. The rank-1 argument holds in both, since the gradient is Wᵀ(I − eeᵀ)t/|Wf|, still one direction per prompt up to the tangent term. `inspect_geometry.py` checks it directly.
- **Comparison images.** These are Lutong's SDXL / SD1.5 / SFT samples (50 prompts; 45 with all 12 images). The method labels were recovered from the page's column order and agree with PickScore's ordering.
- **Feature-space experiments model the objective, not the generator.** They say what the loss asks for, not whether SD1.5 + LoRA can deliver it.

## Reproduce

From the repository root, using the pinned environment in `reward_model/` (`cd reward_model && uv sync --frozen` once):

```bash
uv run --project reward_model python analysis/pickscore_geometry/geometry.py            # A, ~10 s
uv run --project reward_model python analysis/pickscore_geometry/transport_metrics.py   # B, C, ~5 s
uv run --project reward_model python analysis/pickscore_geometry/judge_gates.py         # D at k = 64, ~3 min
uv run --project reward_model python analysis/pickscore_geometry/judge_gates.py 16      # also 128
uv run --project reward_model python analysis/pickscore_geometry/plot.py                # figures, seconds
```

| Result | Script | File |
|---|---|---|
| A: H spectrum, shared vs. prompt-specific accuracy, top-k accuracy, teacher check | `geometry.py` | `results/geometry.json`, `figs/pickscore_geometry.png` |
| B, C: rank of H_c, metric comparison, /k scaling, images per side | `transport_metrics.py` | `results/transport_metrics.json`, `figs/transport_metrics.png` |
| D: gates for every candidate, k = 64 / 16 / 128 | `judge_gates.py` | `results/judge_gates.json`, `_k16.json`, `_k128.json` |
| Pilot table | `pilot_logs.py --runs <logs>` | `results/pilot_logs.json` |

- **Determinism.** Every script is seeded (prompt splits 0, 1, 2 in D; seed 0 elsewhere). Reruns on the same machine reproduce
  the saved JSON files byte for byte.
- **Data.** `data/emb_pickscore_fp16.npz` (12 MB) and `data/emb_cliph_fp16.npz` (3 MB) hold every embedding used, with labels;
  the layout is in `common.py`. `make_embeddings.py` rebuilds them from the caches that
  `reward_model/scripts/pickscore_geometry.py --comparison <Lutong's comparison page>` writes.
- **Pilot logs.** The archived runs are in [the image-training package](../../experiments/diffusion_training/results/training-artifacts/). Running `pilot_logs.py` reads that directory by default. Use `--runs` to select another copy.
- **Transport.** `sinkhorn.py` holds an unchanged copy of the pipeline's `Transport` (from `distillation/transport.py`),
  so this folder does not import the distillation code.
- Every script takes `--help`; missing inputs stop with the step that creates them.
