# Synthetic experiments

Run these modules from the repository root. `world.py` and `models.py` define
the conditional data distributions, student, teacher, and reward models;
`transport.py` fits reward geometry and implements transport and preservation.

| Experiment | Entry point | Configuration |
| --- | --- | --- |
| Small end-to-end check | `python -m synthetic.run --config configs/smoke.json --output output/smoke` | `configs/smoke.json` |
| Main dense campaign | `python -m synthetic.overnight --help` | `configs/dense64.json` |
| Reward-rank / style-count ablation | `python -m synthetic.style_reward_rank --help` | `configs/style_reward_rank64.json` |
| Matched DPO ablation | `python -m synthetic.dpo_style_ablation --help` | `configs/dpo_style_ablation64_20261205.json` |
| Teacher-source fidelity intervention | `python -m synthetic.oracle_teacher_audit --help` | Requires archived run inputs; see [audit notes](../analysis/synthetic_fidelity/README.md) |

Use each module's `--help` for required inputs and output locations. The
[full experiment guide](../docs/SYNTHETIC_EXPERIMENTS.md) documents the earlier
campaigns and their methods. The paper's current plots can be reproduced from
[compact saved evidence](../paper/README.md) without rerunning those campaigns.
