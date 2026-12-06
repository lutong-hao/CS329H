# Synthetic experiments used in the report

The main frontier uses the frozen 64-dimensional campaign, four paired seeds,
400 OT updates and the earlier 8,000-update DPO sweep. The table adds the recorded
DPO learning-rate grid. These are not compute-matched experiments.

| Task | Entry point | Configuration |
| --- | --- | --- |
| Main dense campaign | `synthetic.overnight` | `configs/dense64.json`, staged `configs/overnight64.json` |
| Style count, true rank, and reward corruption | `synthetic.style_reward_rank` | `configs/style_reward_rank64.json` |
| Matched DPO controls | `synthetic.dpo_style_ablation` | `configs/dpo_style_ablation64_20261205.json`, `configs/dpo_style_ablation_extra_20261205.json` |
| Euclidean baseline | `synthetic.refined_euclidean` | Archived base configuration and frozen input bank |

Use module `--help` for run paths. `synthetic.overnight` reads its staged
experiment configuration; do not silently treat its default as the dense grid.
The style/rank config references `cloud_64d_continue.json`. Shared model,
training, geometry, and evaluation helpers remain as dependency modules.

Run the figure reproduction command in [paper/README.md](../paper/README.md)
for the plot without training. Recompute DPO interpolation in a separate copy of
`paper/evidence/dpo_ablation/` with `scripts/analyze_dpo_style_ablation.py
--directory /path/to/copy`. Keep the recorded endpoints, splits, seeds, and
normalization; do not extrapolate when a seed does not bracket the target.

`paper/evidence/synthetic_fidelity/archived_gate_audit.json` retains the fidelity
gates and passing/failing settings discussed in the text. It is archived
measurement evidence, not a new repaired-teacher experiment.
