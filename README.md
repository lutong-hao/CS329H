# Preference-aware distillation

Research code for the CS329H project: synthetic preference-aware transport,
reward-model training, reward subspaces and semantic directions, and controlled
SDXL-to-SD1.5 distillation. This submission snapshot lives on
`pickscore-distillation`.

## Start here

| Component | Code and evidence |
| --- | --- |
| Paper analysis, figures, and compact numerical evidence | [paper/](paper/README.md) |
| Synthetic worlds, OT, DPO, and ablations | [synthetic/](synthetic/README.md), [configs/](configs/), [experiment guide](docs/SYNTHETIC_EXPERIMENTS.md) |
| Preference models, subspace dimensions, and concept interpretation | [preference/](preference/README.md), [analysis map](docs/REPRODUCIBILITY.md) |
| Validated 512px diffusion experiment | [experiments/spot512/](experiments/spot512/README.md), [measured results](results/spot512-2026-12-04/README.md) |
| Earlier diffusion pipeline and diagnostics | [distillation/](distillation/), [training guide](docs/DIFFUSION_TRAINING.md) |
| Matched SD1.5/SDXL generation comparison | [experiments/sd15_sdxl_comparison/](experiments/sd15_sdxl_comparison/README.md) |
| New synthetic teacher-fidelity audit | [analysis/synthetic_fidelity/](analysis/synthetic_fidelity/README.md) |

## Install and verify

Use Python 3.10+ in a virtual environment. GPU training additionally needs a
matching CUDA PyTorch/torchvision installation and pretrained model weights.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip install -r requirements-dev.txt
python -m pytest
python scripts/source_inventory.py verify
```

For figure reproduction alone, install `requirements-analysis.txt` and follow
[the paper instructions](paper/README.md). Regenerating figures uses bundled
observations and does not launch training or cloud resources.

## Reproduce the research

[REPRODUCIBILITY.md](docs/REPRODUCIBILITY.md) maps paper analyses to their code,
configurations, evidence, and data requirements. Large pretrained models,
training checkpoints, raw image banks, and machine-specific credentials are
external inputs. Compact paper evidence is committed under `paper/evidence/`.

The current tree retains scientific implementations and regression tests.
Duplicate source snapshots, old plot builders, and one-off cloud retry,
monitoring, and cleanup scripts were removed after a preservation commit.
[The source inventory](reproducibility/README.md) records their hashes and lets
you recover the original files from this branch's history.
