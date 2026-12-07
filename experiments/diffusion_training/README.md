# SPOT-Diffusion training and evaluation

This branch contains the SD 1.5 image-distillation experiments for CS329H. The final 512px run compared three SPOT settings and two inference schedules for the same Diffusion-DPO weights. Training used 1,000 prompts. Development evaluation used 200 separate prompts with four matched seeds each.

At update 150, HPSv3 favored default SPOT over the original student on 53.07% of the 748 eligible image pairs, with a 95% prompt-bootstrap interval of 49.33–56.82%. The higher-learning-rate and stronger-preservation variants reached 56.95% and 56.55%. See the [results and figures](results/diffusion-512/README.md) and [full comparison with PickScore](results/diffusion-512/report.md).

For a new Linux GPU installation, start with the [public-data training recipe on main](../../README.md#train-the-512px-image-model-from-scratch-on-one-gpu). Run the commands on this page from `experiments/diffusion_training/`.

## Reproduce the figures on CPU

From the repository root, use Python 3.10+ in a virtual environment.

```sh
python -m pip install -r scripts/diffusion_512/requirements-figures.txt
python scripts/diffusion_512/verify_results.py
python scripts/diffusion_512/plot_metrics.py
python scripts/diffusion_512/plot_examples.py
```

The verifier recomputes the checkpoint metrics and external comparisons from bundled observations. The plotting commands write the three paper figures under `output/diffusion-figures/`. The saved-data workflow runs offline after the dependencies are installed.

## Training code and previous experiments

- [512px training and external scoring](docs/DIFFUSION_512.md) covers the ten-step run used in the report, the separate twenty-step preset, the DPO schedule comparison, and external GPU inputs.
- [Earlier experiments](docs/EARLIER_EXPERIMENTS.md) covers the original GPU launcher, notebook, models, data, and transport objective.
- [Teacher-image SFT baseline](baselines/teacher_image_sft/README.md) includes SDXL generation, SD 1.5 LoRA training, paired PickScore evaluation, and independent baseline tests.
- [Earlier results](docs/RESULTS_REVIEW.md) and the [artifact index](results/training-artifacts/README.md) cover the pilot runs and SFT baseline evidence.
- [Cluster setup](docs/CLUSTER_SETUP.md) covers the training environment. With the training dependencies installed, run `python -m unittest discover -s tests`.
