# SPOT-Diffusion

Selective Preference Optimal Transport for Diffusion Model Distillation. This CS329H project compares preference-aware transport with isotropic transport, Diffusion-DPO and teacher-image supervised fine-tuning. The image study adapts Stable Diffusion 1.5 on 1,000 training prompts and evaluates on 200 separate development prompts.

## Reproduce the figures and tables

1. Clone the submitted branch and create a Python 3.10 or 3.11 environment.

   ```bash
   git clone --branch main https://github.com/lutong-hao/CS329H.git
   cd CS329H
   python3 -m venv .venv
   source .venv/bin/activate
   ```

2. Install the pinned analysis packages and run the saved-data workflow.

   ```bash
   python -m pip install -r requirements-analysis.txt
   python scripts/reproduce_submission.py
   ```

3. Open `output/submission/figures/` and `output/submission/tables/`. Allow a few minutes on a laptop CPU and about 1 GB of free disk space beyond the checkout. After installation the command reads the bundled observations offline. It works in a temporary directory to protect the original evidence. Reruns replace generated files of the same name.

| Manuscript output | Generated file or panel | Source |
| --- | --- | --- |
| Table 1 · judge accuracy on 318 shared validation pairs | `table1-shared-validation.csv` | [Model comparisons and sources](paper/evidence/reward_models/README.md) |
| Figure 1 · CLIP-L learning curves | `figure1-judge-scaling.png` | [Scaling experiment](reward_model/scripts/judge_scaling.py), [plotter](paper/python/plot_judge_learning_curve.py) |
| Figure 2 · synthetic utility and preservation | `figure2-synthetic.pdf` and `synthetic-ablations.csv` | [Plot observations](paper/evidence/synthetic_plot_means.json), [measured ablation endpoints](paper/evidence/dpo_ablation/) |
| Figure 3 · image preference and drift | `figure3-image-preference.pdf` and the two individual panel PDFs | [Checkpoint observations and matched external scores](experiments/diffusion_training/results/diffusion-512/README.md) |
| Figure 4 · two seeds, six image columns | `octopus-six-panel-150.pdf` | [Source images and manifest](experiments/diffusion_training/results/diffusion-512/octopus-examples.zip) |
| Figure 5 · gradient coverage and preference prediction | `figure5-sensitivity.png` | [Prompt-grouped statistics](paper/evidence/centered_plot_statistics.json) |
| Figure 6 · semantic responses and nine example images | `figure6-semantic-responses.png` | [Per-anchor measurements](paper/evidence/nonlinear/), [images](paper/examples/) |
| Appendix A, Table 2 · paired preferences through update 150 | `appendix-a-paired-preference.csv` | [Per-seed external scores](experiments/diffusion_training/results/diffusion-512/scores-per-seed.jsonl), [checkpoint metrics](experiments/diffusion_training/results/diffusion-512/pickscore-checkpoints.csv) |

The Figure 1 offline plot uses means and standard deviations recovered from the supplied figure. The training script exports fresh per-seed measurements. Four SigLIP cells in Table 1 are available as manuscript aggregates. The CSV identifies the evidence for each row. [Evidence notes](paper/evidence/reward_models/README.md)

## Run the experiments

| Project directory | What runs there | Inputs and compute |
| --- | --- | --- |
| [reward_model/](reward_model/README.md) | Clean Pick-a-Pic pairs, extract CLIP features and train linear, MLP and bilinear judges for Table 1 and Figure 1 | Seeded prompt split. The authors measured about 10 min for cleaning, 20 h for initial streaming and feature extraction, and 45 min for the scaling sweep on an M3. Saved JPEGs take about 21 GB. |
| [synthetic/](docs/SYNTHETIC_EXPERIMENTS.md) and [configs/](configs/) | Generate the synthetic world, train the reward and diffusion models, compare SPOT with isotropic OT and DPO | The small example below generates its own data. The paper grid uses four seeds, 400 OT updates and up to 8,000 DPO updates. Budget hours to days for full sweeps. |
| [preference/](preference/README.md) and [paper/](paper/README.md) | SigLIP preparation and training, PickScore gradients, cross-validation, bootstrap and semantic plots | Original GPU extraction and refits need model revisions, pair manifests and cached features. Plots read the bundled numerical summaries. |
| [experiments/diffusion_training/](experiments/diffusion_training/README.md) | 512px SD 1.5 LoRA training, checkpoint evaluation, HPSv3 scoring and independent teacher-image SFT baseline | Linux and an NVIDIA CUDA GPU. Slurm is optional. Original jobs used A6000 and H200 GPUs. Allow hours per training arm plus evaluation and model downloads. |
| [distillation/](distillation/) and [experiments/spot512/](docs/DIFFUSION_TRAINING.md) | Earlier transport implementation and matched-derivative diagnostics | The separate image-training package above has its own imports, configurations and tests. Run each package from the directory shown. |
| [analysis/pickscore_geometry/](analysis/pickscore_geometry/README.md) | PickScore geometry, transport comparisons and pilot diagnostics | Bundled feature matrices. About 10 min on a laptop CPU for the supplementary analyses. |
| [reproducibility/](reproducibility/README.md) | Original source hashes, recovery tool and earlier reward-model implementation | Use a full Git clone to verify historical versions. |

### Frozen CLIP-L judges and Figure 1

From the top of the checkout, with `uv` installed, run:

```bash
(cd reward_model && uv sync --frozen && bash scripts/reproduce_paper.sh data features pilot judges)
python paper/python/plot_judge_learning_curve.py \
  --results reward_model/outputs/judge_scaling/results.json \
  --output output/submission/figures/figure1-judge-scaling.png
```

The pipeline downloads the public pairs and builds the prompt-level split. The authors report typical cross-machine variation of about 1–2 percentage points on the 318-pair set. [Pick-a-Pic v2](https://huggingface.co/datasets/liuhuohuo2/pick-a-pic-v2) · [Judge training and tolerances](reward_model/README.md)

### Synthetic data and baselines

```bash
python -m pip install -r requirements.txt
python -m synthetic.run --config configs/smoke.json --output output/synthetic-smoke --seed 0 --device cpu
python -m synthetic.style_reward_rank --config configs/style_reward_rank64.json --output output/style-rank --plan-only
```

The first command after installation runs the small end-to-end example. Remove `--plan-only` from the last command to train the style/rank campaign. For the paper's frozen dense frontier and extended DPO baseline, follow the staged input, config and seed requirements in the [synthetic experiment guide](docs/SYNTHETIC_EXPERIMENTS.md).

### Train the 512px image model from scratch on one GPU

The steps below start from public Pick-a-Pic images, SD 1.5 and PickScore. They build the training bank, fit the preference geometry, train a new rank-8 LoRA adapter and evaluate it. A Linux GPU workstation is sufficient to run the commands without a scheduler. The original jobs used A6000 and H200 GPUs and requested 64 GB of host RAM for bank preparation. Plan for a multi-day workload, including image preparation and generation. The public shards total about 300 GiB of potential network transfer before retries. Use a persistent disk for the selected images, model cache, generated anchors and checkpoints. [Public dataset](https://huggingface.co/datasets/liuhuohuo2/pick-a-pic-v2/tree/f602d48e244a68f04e9bcb6ca2a9ed5bcb578576/data)

**1. Install the GPU environment.** Start in a new directory, or enter `experiments/diffusion_training/` in your existing checkout of `main`. Use Python 3.10 or 3.11 and an NVIDIA driver compatible with CUDA 12.6.

```bash
git clone --branch main https://github.com/lutong-hao/CS329H.git
cd CS329H/experiments/diffusion_training
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu126
python -m pip install -r ../../requirements.txt
python -m pip check
python -c 'import torch; assert torch.cuda.is_available(), "A CUDA GPU is required for training"; print(torch.cuda.get_device_name(0))'
```

**2. Build the input bank from public data.** Keep the same shell and working directory for the remaining steps. Change `SPOT_WORK` here if you want to use a larger disk. Downloads use public, pinned revisions and work without a Hugging Face token.

```bash
export SPOT_WORK="$PWD/output/public-rebuild"
export HF_HOME="$SPOT_WORK/huggingface"
export PICK_512_SOURCE="$SPOT_WORK/public5k-inputs-256"
export PICK_512_ROOT="$SPOT_WORK/campaign"
bash scripts/prepare_public_512_source.sh "$SPOT_WORK"
```

The script discovers all 645 public training shards and scans their metadata. It selects a seeded parent pool of 5,000 training and 500 development prompts, fetches the SDXL-family image bytes, checks their hashes and removes duplicate pixels. The metadata selection uses a minimum of 16 images. The original post-decode minimum of 14 preserves prompts that lose duplicates. The script then imports the pool and caches the pinned SD 1.5, PickScore and CLIP processor files. The parent directory labeled `256` holds validated source images at their original dimensions. This step performs data preparation only and can be restarted with the same command. If repeated network requests exhaust the 400 GiB image-transfer budget, the error reports the cumulative bytes requested. Set `PUBLIC_IMAGE_TRANSFER_GIB` to a larger budget and rerun to reuse verified downloads. [Acquisition script](experiments/diffusion_training/scripts/prepare_public_512_source.sh)

**3. Prepare the 512px experiment and fit its geometry.** Run the first command below once for a new campaign. It selects 1,000 training and 200 development prompts, with 16 teacher images per prompt, and writes `inputs/resolution-preparation.json`. The GPU command generates 16 original-SD-1.5 anchors per prompt, measures PickScore gradients and fits the rank-64 geometry. All subsequent model loads use your local cache.

```bash
inputs="$PICK_512_ROOT/inputs"
python -m distillation.prepare_resolution --source "$PICK_512_SOURCE" --output "$inputs" --short-schedule
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1
python -m distillation.experiment --config "$inputs/resolved-config.json" --output "$inputs" \
  --train-pairs 1000 --eval-pairs 200 --eval-samples 4 --updates 250 --precision fp32 --max-rows 1000000 \
  --manifest "$inputs/data/comparisons.jsonl" --images "$inputs/data" --allow-unlabeled --resume --stop-after geometry
```

**4. Train and evaluate standard SPOT.** Create the run once. Training starts with the public SD 1.5 base weights and initializes a fresh adapter. Evaluation pairs its outputs with the original student using the same prompts and noise seeds.

```bash
run="$PICK_512_ROOT/runs/ot-pres1e-2"
evaluations="$PICK_512_ROOT/evaluations/ot-pres1e-2"
python cluster/fork_training.py create --source "$inputs" --output "$run" \
  --learning-rate 1e-5 --preservation-weight 0.01 --updates 250 \
  --accumulation-steps 4 --gradient-steps 2 --link-inputs
python cluster/fork_training.py run "$run"
python -m distillation.evaluate_checkpoints --source "$inputs" --run "$run" \
  --steps 50 100 150 200 250 --output "$evaluations" --retry-incomplete
```

Check `$run/checkpoint-000150/` for the trained update-150 adapter and `$evaluations/trajectory.json` for the five checkpoint evaluations. After an interruption, rerun the training and evaluation commands against the same directory. To check the trajectory earlier, pass `--stop-after-updates 50` to the training command and evaluate `--steps 50`. Resume training with the full command above. Use the same prepared inputs for the other SPOT settings and the Diffusion-DPO baseline. [Commands for the comparison arms and optional Slurm workflow](docs/IMAGE_REPRODUCTION.md) · [Archived results for comparison](experiments/diffusion_training/results/diffusion-512/README.md)

Checkpoint comparisons use 200 prompts × four seeds on floating-point outputs. The external comparison uses 187 of those prompts × four seeds on matched PNGs. Ties count as half a win. Model revisions, exclusions and uncertainty estimates are documented in the [external evaluation report](experiments/diffusion_training/results/diffusion-512/report.md). The independent [SFT baseline](experiments/diffusion_training/baselines/teacher_image_sft/README.md) has a separate training environment. Additional model and dataset sources include [PickScore](https://huggingface.co/yuvalkirstain/PickScore_v1), [HPSv3](https://huggingface.co/MizzenAI/HPSv3) and [HPDv3](https://huggingface.co/datasets/MizzenAI/HPDv3).

## Check the installation

From the top of the checkout with the virtual environment active:

```bash
python -m pip install -r requirements.txt -r requirements-dev.txt
python -m pip check
python -m pytest -q tests
(cd reward_model && python -m pytest -q tests)
(cd experiments/diffusion_training && python -m unittest discover -s tests)
(cd experiments/diffusion_training/baselines/teacher_image_sft && python -m unittest discover -s tests)
```

The four suites exercise numerical methods, seeded data handling, local model interfaces, checkpoint handling and evaluation on small fixtures. [Detailed reproduction map](docs/REPRODUCIBILITY.md)
