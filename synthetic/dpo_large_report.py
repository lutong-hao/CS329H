"""Summarize all matched-data DPO runs and validation-selected OT controls."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from .efficiency_report import csv_file
from .run import save_json


METRICS = ['normalized_teacher_error', 'normalized_preservation_error',
           'normalized_utility_error', 'teacher_gap_closed', 'content_distance_to_catalog',
           'content_variance_ratio_to_teacher', 'independent_preservation_error']
KEYS = ['family', 'selector', 'teacher_samples', 'objective', 'preservation_cap', 'step']
LABELS = {'preference': 'Preference OT + penalty', 'euclidean': 'Euclidean OT + penalty',
          'dpo_native': 'DPO, preference validation', 'dpo_goal_aware': 'DPO, goal-aware validation'}


def aggregate(rows):
    groups = {}
    for row in rows:
        groups.setdefault(tuple(row[k] for k in KEYS), []).append(row)
    result = []
    for key, group in groups.items():
        assert {r['seed'] for r in group} == {0, 1, 2} and len(group) == 3
        entry = dict(zip(KEYS, key), seeds=3)
        for metric in METRICS:
            entry[metric + '_mean'] = float(np.mean([r[metric] for r in group]))
            entry[metric + '_std'] = float(np.std([r[metric] for r in group], ddof=1))
        entry['validation_feasible_seeds'] = sum(r.get('validation_feasible', True) for r in group)
        entry['joint_test_successes'] = sum(r['normalized_teacher_error'] <= .4 and
                                          r['normalized_preservation_error'] <= .01 for r in group)
        entry['candidates'] = [r['candidate'] for r in group]
        entry['teacher_outputs'] = group[0]['teacher_outputs']
        result.append(entry)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--directory', default='results/dpo_large')
    args = parser.parse_args()
    root = Path(args.directory)
    protocol = json.loads((root / 'seed0/protocol.json').read_text())['protocol']
    runs = [json.loads((root / f'seed{seed}/summary.json').read_text()) for seed in protocol['seeds']]
    selected, grid = [], []
    for run in runs:
        lookup = {(r['candidate'], r['step']): r for r in run['results']}
        for row in run['results']:
            grid.append({k: row[k] for k in ['seed', 'candidate', 'step', 'beta_dpo', 'lr', 'wall_seconds', 'training_pair_presentations']} |
                        row['metrics'] | {'validation_nll': row['preference_validation']['expected_noisy_nll']})
        for choice in run['choices']:
            row = lookup[choice['candidate'], choice['step']]
            selected.append({k: v for k, v in choice.items() if k != 'validation'} |
                {'family': 'dpo', 'teacher_samples': choice.get('teacher_samples', 0),
                 'objective': choice.get('objective', 'preference'), 'preservation_cap': choice.get('preservation_cap', None)} |
                row['metrics'])
    for seed in protocol['seeds']:
        prior = json.loads((Path(protocol['efficiency_source']) / f'seed{seed}/summary.json').read_text())
        for choice in prior['choices']:
            row = next(r for r in prior['results'] if all(r[k] == choice[k] for k in ['teacher_samples', 'family', 'step', 'lambda']))
            selected.append({k: v for k, v in choice.items() if k != 'validation'} |
                {'selector': 'goal_aware', 'candidate': f"{choice['family']}_l{choice['lambda']:g}",
                 'teacher_outputs': row['teacher_outputs']} | row['metrics'])
    summary = aggregate(selected)
    csv_file(root / 'metrics.csv', grid)
    csv_file(root / 'selected.csv', selected)
    save_json(root / 'summary.json', {'selected': summary, 'dpo_endpoints': len(grid),
        'dpo_trajectories': len(protocol['seeds']) * len(protocol['betas']) * len(protocol['learning_rates']),
        'protocol': protocol, 'peak_rss_mib': max(r['peak_rss_mib'] for r in runs),
        'wall_seconds_by_seed': [r['wall_seconds'] for r in runs]})

    def points(family, n):
        return sorted([r for r in summary if (r['family'] == family and r['selector'] == 'goal_aware'
            and r['teacher_samples'] == n and r['objective'] == 'content' and r['preservation_cap'] == .01)
            or (family == 'dpo_native' and r['family'] == 'dpo' and r['selector'] == 'native')], key=lambda r: r['step'])

    plt.rcParams.update({'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False})
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 7.0), constrained_layout=True)
    for col, n in enumerate([4, 256]):
        for family, color in [('preference', '#21877d'), ('euclidean', '#a97035'), ('dpo', '#3865a3'), ('dpo_native', '#b75a73')]:
            data = points(family, n)
            label = LABELS['dpo_goal_aware' if family == 'dpo' else family]
            for ax, metric in zip(axes[:, col], METRICS[:2]):
                ax.plot([r['step'] for r in data], [r[metric + '_mean'] for r in data], color=color, marker='o', ms=4, label=label)
        axes[0, col].set_title(f'Teacher validation budget: {n} outputs / prompt')
        for ax, metric, threshold in zip(axes[:, col], METRICS[:2], [.4, .01]):
            ax.set_xscale('log'); ax.set_yscale('log')
            ax.axhline(threshold, color='#777777', linestyle=':', linewidth=1)
            ax.set(xlabel='Updates per candidate', ylabel='Content error' if metric == METRICS[0] else 'Preservation error')
            ax.grid(alpha=.15)
        axes[0, col].legend(fontsize=7)
    fig.savefig(root / 'dpo_comparison.png', dpi=170)
    plt.close(fig)

    def cell(row, key):
        return f"{row[key + '_mean']:.4f} ± {row[key + '_std']:.4f}"
    lines = [
        '# Diffusion-DPO baseline with the larger comparison dataset', '',
        'Three seeds; all 18 DPO trajectories and 126 checkpoints are retained. Each DPO trajectory uses the unchanged denoising preference loss from `synthetic/dpo.py`, the frozen original student, identical noise/timesteps within each pair, and velocity-to-epsilon conversion. Teacher samples, learned reward gradients and true factors never enter its training loss.', '',
        '## Matched inputs and honest selection', '',
        '- DPO receives the exact 200,000 observed broader-support comparisons used by the width-256 reward: 1,024 training contexts, item noise 0.5, and stochastic Bradley–Terry labels. Dataset hashes match for every seed. Its native selector uses the same 4,096 held-out catalog comparisons used for reward checkpoint selection.',
        '- The grid was declared before these test results: beta = 1, 10, 100; learning rate = 0.0001, 0.0003; batch = 64; endpoints = 100, 200, 400, 800, 1,200, 4,000, 12,000 updates. Four corruption draws per validation pair estimate expected noisy loss. At 1,200 and 12,000 updates there are 76,800 and 768,000 training pair presentations, sampled with replacement; equal available labels do not imply equal data passes.',
        '- **Native DPO** selects beta/lr by preference validation loss separately at each endpoint. It needs no teacher outputs for training or selection.',
        '- **Goal-aware DPO** selects beta/lr with the identical learned-subspace or learned-reward mismatch and preservation cap used by OT. It reuses the stronger reward and teacher-derived geometry for validation only. This is explicitly a teacher-aware selection variant, not a zero-teacher pipeline. All selections were saved before test evaluation.',
        '- Each goal-aware DPO condition uses 64 × min(N,64) teacher anchors plus 16 × N validation teacher outputs: 320 / 1,280 / 5,120 / 8,192 for N = 4 / 16 / 64 / 256. OT uses 80 × N: 320 / 1,280 / 5,120 / 20,480. Count reward-fitting compute for goal-aware DPO as well. Test reference outputs are evaluation only; their measurements match the existing OT study.',
        '- DPO tunes six candidates; each OT family tunes three penalties. Longer DPO endpoints address its cheaper updates but are not an exact compute match. Saved DPO checkpoint timings include earlier validation passes and concurrent-process contention. Native DPO avoids reward fitting; teacher-aware selection does not.', '',
        '## Main comparison', '',
        'Content error is conditional squared sliced-Wasserstein distance to the teacher in the true preference subspace. Preservation error is the analogous distance to the original student in the true complement. Both are normalized; the original is (1,0), the teacher reference (0,1), and the target (0,0). Truth is used only after selection. Lower is better. Tables show mean ± sample standard deviation; three seeds do not support precise population claims.', '',
    ]
    for n in [4, 256]:
        lines += [f'### N = {n}; content-based goal selection with preservation cap 0.01', '',
            '| Method / updates | Content error ↓ | Preservation error ↓ | Joint test target ≤ 0.4 / 0.01 |',
            '|---|---:|---:|---:|']
        for family in ['preference', 'euclidean', 'dpo', 'dpo_native']:
            for row in points(family, n):
                if row['step'] not in ([1200, 12000] if family.startswith('dpo') else [1200]):
                    continue
                label = LABELS['dpo_goal_aware' if family == 'dpo' else family]
                lines.append(f"| {label}, {row['step']:,} | {cell(row, METRICS[0])} | {cell(row, METRICS[1])} | {row['joint_test_successes']}/3 seeds |")
        lines.append('')
    lines += ['![All declared update counts](dpo_comparison.png)', '',
        'Curves are three-seed means; both axes are logarithmic. Goal-aware curves use content selection and cap 0.01. Native DPO is the same curve in both columns because its selector does not use teacher samples. CSV/JSON files include every seed, all four teacher budgets, all three caps, utility-based selection, and validation-infeasible cases.', '',
        '## Utility, fidelity and resources', '',
        '| DPO selection / updates (goal-aware: N=256) | Utility gap closed | Prototype squared distance | Feasible validation seeds |',
        '|---|---:|---:|---:|']
    for family in ['dpo', 'dpo_native']:
        for row in points(family, 256):
            if row['step'] in [1200, 12000]:
                lines.append(f"| {family}, {row['step']:,} | {100 * row['teacher_gap_closed_mean']:.1f}% | {cell(row, 'content_distance_to_catalog')} | {row['validation_feasible_seeds'] if family == 'dpo' else 'Not constrained'} |")
    times = ', '.join(format(r['wall_seconds'], '.1f') for r in runs)
    lines += ['', 'True utility is linear and unbounded away from the prototype catalog. Exceeding the teacher’s mean reward is not evidence of matching its distribution. Goal-aware checkpoint selection changes which model is highlighted, not the DPO training objective; there is no explicit complementary-feature penalty in DPO.', '',
        f"Peak process memory: {max(r['peak_rss_mib'] for r in runs):.1f} MiB. End-to-end times for the concurrently run seeds: {times} seconds. No VM or new reward/OT training was needed.", '',
        '## Reproduce', '', '```bash',
        'bash scripts/python.sh -m synthetic.dpo_large --seed 0',
        'bash scripts/python.sh -m synthetic.dpo_large --seed 1',
        'bash scripts/python.sh -m synthetic.dpo_large --seed 2',
        'bash scripts/python.sh -m synthetic.dpo_large_report', '```', '',
        'Protocol: `configs/dpo_large.json`. Per-seed `selection.json` records decisions made before test access; `data.json` records equality checks. `metrics.csv` contains all 126 candidate endpoints; `selected.csv` includes every declared DPO selector plus the existing OT controls. `summary.json` contains three-seed aggregates. Smoke tests are excluded.', '']
    (root / 'RESULTS.md').write_text('\n'.join(lines))
    print(root / 'RESULTS.md')


if __name__ == '__main__':
    main()
