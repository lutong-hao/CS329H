# Reward model: training our own preference judge

Code for training Bradley–Terry preference judges on frozen CLIP ViT-L/14 features from
Pick-a-Pic v2, comparing them with PickScore, and measuring the judges' gradient geometry
(H = E[g gᵀ], g = ∇ reward). It is a self-contained copy of the `spot` package from our working repo, so it
runs on its own. It reproduces the report section *"Learning our own preference judge"* (Table 1 left,
Figures 1–2) and the teacher check (the judge prefers SDXL over SD 1.5).

Not here: distillation (`../distillation/`), the SigLIP judges (Table 1 right) and the subspace/semantic
section, which live in teammates' code. `spot/distill`, `spot/ot` and `spot/eval` are placeholders.

## Quick start (about 5 minutes)

```bash
cd reward_model
uv sync                                   # exact versions from uv.lock (Python 3.10–3.12; we used 3.11)
uv run python scripts/check_env.py        # packages, device, seeding
uv run pytest                             # 23 unit tests
uv run python scripts/judge_scaling.py --help    # every script documents its inputs and outputs
```

Without uv: `pip install -r requirements.txt` from this folder (pinned versions, exported from `uv.lock`).

**Hardware.** Everything except SDXL image generation runs on a laptop. We used one Apple M3 (MPS). The
device is picked automatically: CUDA, then MPS, then CPU.

**Storage.** Features and results take about 1 GB. Model caches: CLIP-L 0.9 GB, PickScore and CLIP-H
about 4 GB each, SDXL about 7 GB. To keep them off the laptop disk, copy `configs/local.example.yaml` to
`configs/local.yaml` (gitignored) and set `storage_root`. `import spot` then points `HF_HOME` and
`TORCH_HOME` there, and `data/` and `outputs/` can be symlinks into the same folder.

## Data

Pick-a-Pic v2, from the full re-upload [`liuhuohuo2/pick-a-pic-v2`](https://huggingface.co/datasets/liuhuohuo2/pick-a-pic-v2)
(the original `yuvalkirstain/pickapic_v2` is no longer public). Nothing is downloaded by hand: the
scripts stream the files they need.

- `prepare_pickapic.py` keeps 100k clean pairs: it drops ties, identical-image pairs and duplicates,
  randomizes A/B order (raw image 0 wins 63% of the time) and splits by prompt into about 80k / 10k / 10k.
- `extract_clip_features.py` computes frozen OpenAI CLIP ViT-L/14 image and text features.
  `--save-images` also keeps the JPEGs (about 21 GB), which only the `images` stage needs.
- The official `validation_unique` split (500 pairs, 318 after dropping ties and identical images) is
  downloaded on demand. PickScore never trained on it, so it is where we compare with PickScore.

## Reproducing the results

`scripts/reproduce_paper.sh` runs the stages in order. Each stage reads only what earlier stages wrote:

```bash
bash scripts/reproduce_paper.sh data features     # one-time: pair table + CLIP features
bash scripts/reproduce_paper.sh pilot             # 30k-pair pilot experiments
bash scripts/reproduce_paper.sh judges figures    # final judges + report figures
bash scripts/reproduce_paper.sh all               # everything
```

| Stage | Runs | Time (M3) | Writes |
|---|---|---|---|
| `data` | `prepare_pickapic.py` | ~10 min | `data/pickapic/` |
| `features` | `extract_clip_features.py --save-images`, `check_features.py` | ~20 h (download-bound, resumable) | `data/features/pickapic/`, `data/images/pickapic/` |
| `pilot` | `make_feature_subset.py`, `train_reward.py`, `subspace_analysis.py`, `structure_tests.py` | ~7 min | `data/features/pickapic_30k/`, `outputs/{reward,subspace_mlp,structure}/` |
| `anchors` | `generate_anchor_bank.py` (SD 1.5 50×4, SDXL 45×1), `anchor_analysis.py` | ~4–8 h, minutes on a GPU | `data/anchors/`, `outputs/anchors/` |
| `pickscore` | `pickscore_geometry.py`, `discriminative_geometry.py`* | ~15 min | `outputs/{pickscore,discriminative}/` |
| `judges` | `judge_scaling.py`, `judge_h_controls.py` | ~45 min + 5 s | `outputs/{judge_scaling,judge_h_controls}/` |
| `images` (optional) | `finetune_clip.py`, `pickscore_h_coordinates.py`, `frozen_backbone_heads.py` | ~2 h + ~15 min + ~11 h | `outputs/{finetune_clip,pickscore_coords,frozen_backbones}/` |
| `figures` | `explain_figs.py`, `plot_judge_scaling.py`, `plot_pickscore_evidence.py`** | seconds | `reports/figs/` |

\* Needs a teammate's comparison file (`COMPARISON=path bash scripts/reproduce_paper.sh pickscore`);
skipped without it. It only feeds the supplementary `pickscore_acc_vs_k.png`.
\** `plot_pickscore_evidence.py` also needs `outputs/pickscore_coords/` from the `images` stage.

`judge_h_controls.py` reads the committed heads in `checkpoints/heads_80k/` by default, so it runs without
`judge_scaling.py` (pass `--heads-dir outputs/judge_scaling` to use a fresh rerun).

**Quick checks** that exercise the code at a fraction of the cost:

```bash
uv run python scripts/judge_scaling.py --sizes 3000 --seeds 0 --out outputs/judge_scaling_quick
uv run python scripts/finetune_clip.py --images data/images/pickapic --train-minutes 2 --test-pairs 200
```

**Two feature sets.** The pilot experiments ran on a **30,570-pair subset** (24,337 / 3,157 / 3,076
train / val / test): the whole source files that `extract_clip_features.py --max-pairs 30000` picks in a
seeded order. `make_feature_subset.py` cuts exactly that subset out of the full features in seconds, and
the pilot scripts default to it (`data/features/pickapic_30k`). The final judges use all 100k pairs.

## Report results → scripts

| In the report | Script | Expected |
|---|---|---|
| Table 1 (left), 80k pairs: CLIP score / linear / MLP / bilinear, test and `validation_unique` | `judge_scaling.py` | test 62.3 / 66.8 / 67.0 / 67.2; val 58.2 / 64.9 / 63.5 / 64.9 |
| Table 1, small MLP† pilot row | `train_reward.py` (pilot) | test 63.8, val 64.5 |
| PickScore on the 318 `validation_unique` pairs | `pickscore_geometry.py` | 73.6% |
| Fig. 1: accuracy vs. training pairs, gap to PickScore | `plot_judge_scaling.py` | `reports/figs/judge_scaling.pdf` |
| Top-1 share of H falls with data: MLP 0.99 → 0.73, bilinear 0.97 → 0.64 | `judge_scaling.py` | same table |
| Fig. 2: one direction holds 98% / 80% of tr H; alone it ranks at 62% / 59% | `explain_figs.py`, `pickscore_geometry.py`, `plot_pickscore_evidence.py` | `reports/figs/pickscore_one_direction.pdf` |
| Image-only head within 0.6 points; top-k vs. PCA vs. random (k=1: 62.8 / 53.2 / 51.4) | `structure_tests.py` (pilot) | `outputs/structure/results.md` |
| Untrained heads need 42–233 directions for 90% of tr H | `judge_h_controls.py` | `outputs/judge_h_controls/results.md` |
| Partial CLIP-L fine-tune: 62.8% vs. 64.8% for a frozen bilinear head | `finetune_clip.py` | `outputs/finetune_clip/results.md` |
| PickScore's top direction: 80% of tr H in the embedding vs. 60% in the 1280-d features | `pickscore_h_coordinates.py` | `outputs/pickscore_coords/results.md` |
| Teacher check: judge prefers SDXL in 88% of comparisons (95% CI 80–94%), CLIP score 57% | `anchor_analysis.py` | `outputs/anchors/teacher_check.md` |

Supplementary: frozen CLIP-H vs. CLIP-L heads (`frozen_backbone_heads.py`) and PickScore accuracy inside its
top-k directions (`discriminative_geometry.py`).

**Tolerance.** On the same machine and seed, CPU/MPS runs reproduce exactly: reruns of `train_reward.py`,
`structure_tests.py`, `judge_h_controls.py` and the full `judge_scaling.py` matched our tables to every
printed digit. On other hardware or library versions, expect about ±0.5 points on the 10,006 test pairs and
±1–2 points on the 318 `validation_unique` pairs (one pair is 0.3 points), about the seed-to-seed sd.
`finetune_clip.py` stops on a wall-clock budget, so pass `--max-pairs 3540` to match our run.

## Where things are

```
configs/base.yaml        shared settings: CLIP model, seed, split sizes, head hyperparameters
spot/                    library imported by every script
  data/pickapic.py       Pick-a-Pic cleaning, prompt-level split, A/B swap, seeded file subsets
  features/clip.py       frozen CLIP encoder for JPEG bytes and prompts
  reward/                Bradley–Terry heads (CLIP score, linear, MLP, bilinear) and training/eval
  geometry/subspace.py   reward gradients, H, eigenbases, PCA, projected heads
  utils/                 config, path resolving, input checks, seeding, device choice
scripts/                 one entry point per experiment (tables above); all accept --help
tests/                   unit tests
checkpoints/             trained judge heads and how to load them (checkpoints/README.md)
notebooks/               Colab notebook for feature extraction on a GPU
data/, outputs/, reports/figs/   created by the scripts (not committed)
```

Other scripts: `check_features.py` (feature sanity check), `fetch_pickapic_images.py` (save raw images to
look at), `build_spot_basis.py` (the k = 16 basis handed to distillation), and `bilinear_heads.py`,
`hybrid_basis_test.py`, `gradient_diagnostics.py` (follow-ups not in the report). Feature extraction can
also run on Colab: `bash scripts/make_colab_bundle.sh`, then `notebooks/colab_clip_features.ipynb`.

## Reproducibility details

- **Seeds.** `configs/base.yaml` sets `seed: 0`; `spot.utils.set_seed` seeds Python, NumPy and PyTorch.
  Multi-seed tables use seeds 0, 1, 2. Splits, A/B swaps, subsets and anchor-image noise are seeded too.
- **Pinned models.** CLIP is OpenAI ViT-L/14 with QuickGELU (768-d); changing it means recomputing all
  features. PickScore is pinned to revision `a4e4367`.
- **Missing inputs** stop with the step that creates them, e.g.
  `error: missing input .../outputs/judge_scaling/results.json -> run scripts/judge_scaling.py first`.
- **Long jobs resume.** Feature extraction, CLIP-H extraction and anchor generation skip finished work.
