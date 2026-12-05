"""Paired four-seed OT cutoff comparisons with a fixed 8,000-update DPO baseline."""
import csv
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev

import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'output/overnight64/plots-20261118'
STEPS = (400, 800, 1200)
SERIES = [
    ('preference', 3e-5, 'Preference OT · LR 0.00003', '#56a4c8', 'o'),
    ('preference', 1e-4, 'Preference OT · LR 0.0001', '#0072b2', 'o'),
    ('preference', 3e-4, 'Preference OT · LR 0.0003', '#003f5c', 'o'),
    ('euclidean', 3e-5, 'Euclidean OT · LR 0.00003', '#dbad53', 's'),
    ('euclidean', 1e-4, 'Euclidean OT · LR 0.0001', '#df762b', 's'),
    ('euclidean', 3e-4, 'Euclidean OT · LR 0.0003', '#9b3510', 's'),
    ('dpo', 1e-4, 'Diffusion DPO · LR 0.0001', '#af78c1', '^'),
    ('dpo', 3e-4, 'Diffusion DPO · LR 0.0003', '#6b2f90', '^'),
]


def aggregate():
    groups = defaultdict(dict)
    raw = json.loads((OUT / 'metrics.json').read_text())
    for r in raw:
        k = (json.dumps(r['spec'], sort_keys=True), r['step'])
        assert r['seed'] not in groups[k], ('duplicate seed', k, r['seed'])
        groups[k][r['seed']] = r
    records = []
    for (spec, step), seeds in sorted(groups.items()):
        assert set(seeds) == {0, 1, 2, 3}, (spec, step, set(seeds))
        s = json.loads(spec)
        xs = [seeds[i]['test']['normalized_preservation_error'] for i in range(4)]
        ys = [100 * seeds[i]['test']['teacher_gap_closed'] for i in range(4)]
        records.append(dict(method=s['method'], lr=s['lr'], step=step,
                            parameter='beta' if s['method'] == 'dpo' else 'lambda',
                            value=s.get('lambda', s.get('beta')), n_seeds=4,
                            style_error=mean(xs), reward_gap_closed_pct=mean(ys),
                            style_sd=stdev(xs), reward_pct_sd=stdev(ys)))
    assert len(records) == 170
    for step in STEPS:
        for method, lr, *_ in SERIES:
            selected = select(records, method, lr, step)
            assert len(selected) == (4 if method == 'dpo' else 9)
    (OUT / 'paired-means.json').write_text(json.dumps(records, indent=2) + '\n')
    with (OUT / 'paired-means.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    return records


def select(records, method, lr, step):
    return sorted([r for r in records if r['method'] == method and r['lr'] == lr
                   and r['step'] == (8000 if method == 'dpo' else step)],
                  key=lambda r: r['value'], reverse=True)


def plot(records, mode):
    fig, axes = plt.subplots(2, 3, figsize=(16, 10), sharey=True)
    fig.subplots_adjust(left=.065, right=.985, top=.76, bottom=.14, hspace=.30, wspace=.12)
    fig.suptitle('Reward–style tradeoffs: OT training progress vs. diffusion DPO',
                 x=.065, y=.978, ha='left', fontsize=20, fontweight='bold')
    fig.text(.065, .932, '64 dimensions · paired means over seeds 0–3 · DPO fixed at 8,000 updates in every panel', fontsize=12)
    handles = [Line2D([], [], color=c, linewidth=2,
                      linestyle='-' if mode == 'lines' else '',
                      marker=None if mode == 'lines' else marker,
                      label=label) for _, _, label, c, marker in SERIES]
    fig.legend(handles=handles, loc='upper left', bbox_to_anchor=(.059, .903),
               frameon=False, ncol=3, fontsize=10, handlelength=3, columnspacing=2)
    ymin = min(-2, min(r['reward_gap_closed_pct'] for r in records) - 2)
    ymax = math.ceil(max(r['reward_gap_closed_pct'] for r in records) / 20) * 20 + 3
    xmin = min(r['style_error'] for r in records) * .7
    xmax = max(r['style_error'] for r in records) * 1.5
    assert xmin > 0
    for col, step in enumerate(STEPS):
        for row in range(2):
            ax = axes[row, col]
            for method, lr, label, color, marker in SERIES:
                sweep = select(records, method, lr, step)
                xs = [r['style_error'] for r in sweep]
                ys = [r['reward_gap_closed_pct'] for r in sweep]
                if mode == 'lines':
                    ax.plot(xs, ys, color=color, linewidth=1.9)
                else:
                    ax.scatter(xs, ys, color=color, marker=marker, s=28,
                               alpha=.85, edgecolors='white', linewidths=.4, zorder=3)
            ax.set_xscale('log')
            ax.set_ylim(ymin, ymax)
            ax.set_xlim((xmin, xmax) if row == 0 else (.001, 1.2))
            ticks = [.0001, .001, .01, .1, 1, 10, 100]
            ticks = [x for x in ticks if ax.get_xlim()[0] <= x <= ax.get_xlim()[1]]
            ax.set_xticks(ticks, [f'{x:g}' for x in ticks])
            ax.grid(alpha=.16)
            ax.spines[['top', 'right']].set_visible(False)
            if row == 0:
                ax.set_title(f'OT: {step:,} updates', fontsize=13, fontweight='bold', pad=12)
            else:
                ax.set_title('Detail: style error 0.001–1.2', fontsize=11, pad=10)
            if col == 0:
                ax.set_ylabel('Teacher reward gap closed (%)')
            if row == 1:
                ax.set_xlabel('Normalized style error (log scale; lower is better)')
    explanation = ('Solid lines connect tested λ values for OT and β values for DPO, in parameter order. No smoothing or pooled frontier.'
                   if mode == 'lines' else
                   'Each point is one tested λ (OT) or β (DPO), averaged across all four seeds. No connecting lines or pooled frontier.')
    fig.text(.065, .078, explanation, fontsize=10)
    fig.text(.065, .047, 'Top row shows every setting; bottom row magnifies low style error. Style error: original student = 0, teacher = 1.', fontsize=10)
    for ext in ('png', 'pdf'):
        fig.savefig(OUT / f'ot400-800-1200-dpo8000-{mode}.{ext}', dpi=170)
    plt.close(fig)


if __name__ == '__main__':
    data = aggregate()
    for mode in ('lines', 'points'):
        plot(data, mode)
    print('Verified 680 seed records → 170 four-seed means; saved both plot versions.')
