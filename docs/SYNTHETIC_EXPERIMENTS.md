# Synthetic experiments

The synthetic experiments separate reward-sensitive directions from directions
that should remain close to the original student. Configurations and seeds are
committed under `configs/`; learned generators and saved trajectories are
external run artifacts.

## Main components

| Component | Implementation |
| --- | --- |
| Conditional worlds and latent content/style factors | `synthetic/world.py`, `synthetic/highdim.py` |
| Student, teacher, and preference models | `synthetic/models.py`, `synthetic/run.py` |
| Reward-gradient geometry, OT, and complementary preservation | `synthetic/transport.py` |
| Evaluation, matched draws, and normalized metrics | `synthetic/benchmark.py`, `synthetic/efficiency.py` |
| Diffusion DPO and larger sweeps | `synthetic/dpo.py`, `synthetic/dpo_large.py`, `synthetic/overnight.py` |
| Style/rank and reward-corruption controls | `synthetic/style_reward_rank.py` |
| Metric/penalty and baseline controls | `synthetic/metric_penalty_ablation.py`, `synthetic/additional_baselines.py` |
| Matched DPO style ablations | `synthetic/dpo_style_ablation.py`, `scripts/analyze_dpo_style_ablation.py` |

The other `synthetic` modules retain the earlier adaptive, efficiency, prompt,
anchor-count, and geometry-replay experiments. They contain distinct scientific
controls rather than copies of the current plot builders.

## Entry points

A small end-to-end implementation check:

```bash
python -m synthetic.run --config configs/smoke.json --output output/smoke
```

Inspect the final style/rank campaign plan without training:

```bash
python -m synthetic.style_reward_rank \
  --config configs/style_reward_rank64.json \
  --output output/style-rank-plan --plan-only
```

The style/rank campaign varies one factor at a time, preserves the original
seed-level generator-readiness records, and shares inputs between compared
methods. DPO reuses the archived comparison data and frozen student; the two
configuration files `dpo_style_ablation64_20261205.json` and
`dpo_style_ablation_extra_20261205.json` describe the original grid and extension.
Use `python -m synthetic.dpo_style_ablation --help` for archive paths and flags.

`synthetic.overnight` takes a staged experiment root and reads
`configs/overnight64.json` within it. `configs/dense64.json` records the later
dense campaign settings; do not assume the default overnight plan is that dense
configuration. Earlier `cloud_*`, `efficiency_*`, and pilot configurations remain
because they define distinct recorded experiments.

## Reproduce saved analyses

Use [the paper instructions](../paper/README.md) to reproduce current figures
from committed compact inputs. No model training is needed for that path.

The original saved-endpoint DPO analysis can also be regenerated into a separate
copy of `paper/evidence/dpo_ablation/`:

```bash
python scripts/analyze_dpo_style_ablation.py --directory /path/to/evidence-copy
```

Keep the exact split, model/data hashes, optimizer budgets, and normalization
when comparing reruns. Interpolated matched-error summaries and displayed test
frontiers are descriptive summaries, not independently selected policies.
The paper records the limits of four-seed comparisons and generator-readiness
failures; cleanup does not remove those observations.

Historical snapshot plots, retired cloud launchers, and the earlier experiment
journal remain recoverable in this branch's history. The current paper builders
replace those presentation scripts; [the source inventory](../reproducibility/README.md)
records original code hashes and locations.
