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
| [experiments/diffusion_training/](experiments/diffusion_training/README.md) | 512px SD 1.5 LoRA training, checkpoint evaluation, HPSv3 scoring and independent teacher-image SFT baseline | Linux, CUDA and Slurm for the provided cluster jobs. Original jobs used A6000 and H200 GPUs. Allow hours per training arm plus evaluation and model downloads. |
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

### 512px image training and scoring on a GPU cluster

Run the nested package from its own directory so Python loads the image-training implementation. Set up the CUDA environment and model cache following the cluster guide. The original stack uses PyTorch 2.8.0, torchvision 0.23.0 and CUDA 12.6. The command below creates the ten-step campaign plan before any GPU jobs are submitted.

```bash
cd experiments/diffusion_training
export PICK_REPO_ROOT="$PWD"
export PICK_512_PROFILE=16-images-10-steps
export PICK_512_SOURCE=/absolute/path/to/prepared-pickapic-bank
export PICK_512_ROOT=/absolute/path/to/new-campaign
bash cluster/public1k512.sh plan
```

Use your own paths and scheduler allocation. The plan, submission, checkpoint-50/100/150/200/250 evaluations, two SPOT variants and HPSv3 setup are described in the linked guide. Rendering the original samples requires the frozen input bank and matching adapters. The repository includes their recorded outputs. The 6.9 GB collaborator archive described in the inventory is an earlier prepared input bundle and has no public download URL in this repository. [Cluster setup](experiments/diffusion_training/docs/CLUSTER_SETUP.md) · [Step-by-step GPU commands for all arms](docs/IMAGE_REPRODUCTION.md) · [Bank preparation](experiments/diffusion_training/docs/PUBLIC_5K_64_ANCHORS.md) · [Bundle inventory](experiments/diffusion_training/results/shared-inputs-2026-12-03/README.md)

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
