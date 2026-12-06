# Synthetic preference-aware transport

The current report uses the main frozen-generator frontier, style-count and
reward-corruption ablations, true-rank controls, and matched DPO comparisons.
See [the experiment guide](../docs/SYNTHETIC_EXPERIMENTS.md) for entry points and
configuration files. `world.py`, `models.py`, and `transport.py` define the world,
diffusion models, and preference-aware matching/preservation objective.

Shared dependencies remain because the reported drivers import them. Historical
standalone analyses and plot builders are in Git history. To reproduce only the
current figures, use [paper/README.md](../paper/README.md).
