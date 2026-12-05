"""Plot fixed-update parameter sweeps separately for each method and learning rate."""
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'output/overnight64/recovery-20261117'
rows = json.loads((OUT / 'paired-results.json').read_text())
styles = {3e-5: (0, (1, 2)), 1e-4: (0, (5, 3)), 3e-4: '-'}
lr_labels = {3e-5: '0.00003', 1e-4: '0.0001', 3e-4: '0.0003'}
methods = [('preference', 'Preference OT', '#136783', 'lambda'),
           ('euclidean', 'Euclidean OT', '#b45e26', 'lambda'),
           ('dpo', 'Diffusion DPO', '#80529c', 'beta')]

fig, axes = plt.subplots(1, 2, figsize=(13, 7))
fig.subplots_adjust(left=.075, right=.98, bottom=.20, top=.67, wspace=.25)
fig.suptitle('Reward–style tradeoffs by method and learning rate',
             x=.075, y=.975, ha='left', fontsize=19, fontweight='bold')
fig.text(.075, .918, '64 dimensions · 400 updates · means across the same four seeds', fontsize=12)
for method, label, color, parameter in methods:
    for lr, linestyle in styles.items():
        sweep = [r for r in rows if r['step'] == 400 and
                 r['spec']['method'] == method and r['spec']['lr'] == lr]
        if not sweep:
            continue
        assert len(sweep) >= 2
        sweep.sort(key=lambda r: r['spec'][parameter], reverse=True)
        for ax in axes:
            ax.plot([r['style'] for r in sweep], [r['reward_pct'] for r in sweep],
                    color=color, linestyle=linestyle, linewidth=2,
                    label=f'{label} · LR {lr_labels[lr]}')
routing = sorted([r for r in rows if r['spec']['method'] == 'routing'],
                 key=lambda r: r['spec']['probability'])
for i, ax in enumerate(axes):
    visible = [r for r in routing if i == 0 or r['style'] > 0]
    ax.plot([r['style'] for r in visible], [r['reward_pct'] for r in visible],
            color='#2c8063', linewidth=1.7, alpha=.8, label='Random teacher routing')
    ax.set_ylabel('Teacher reward gap closed (%)')
    ax.grid(alpha=.15)
    ax.spines[['top', 'right']].set_visible(False)
axes[0].set_xscale('symlog', linthresh=.003)
axes[0].set(xlim=(-.0005, 1.15), ylim=(-2, 105),
            xlabel='Normalized style error (linear near zero, then log)', title='Full range')
axes[0].set_xticks([0, .003, .01, .1, 1], ['0', '.003', '.01', '.1', '1'])
axes[1].set(xscale='log', xlim=(.001, .6), ylim=(-1, 40),
            xlabel='Normalized style error (log scale, lower is better)', title='Detail at low style error')
axes[1].set_xticks([.001, .003, .01, .03, .1, .3], ['.001', '.003', '.01', '.03', '.1', '.3'])
handles, labels = axes[0].get_legend_handles_labels()
fig.legend(handles, labels, loc='upper left', bbox_to_anchor=(.067, .882),
           frameon=False, ncol=3, fontsize=10, handlelength=3.1, columnspacing=2)
fig.text(.075, .10, 'Each line connects tested settings in parameter order: λ for OT, β for DPO, teacher-call probability for routing.', fontsize=10)
fig.text(.075, .065, 'No point markers or pooled frontier. SFT has only one observation per learning rate, so it cannot form a curve here.', fontsize=10)
for suffix in ['png', 'pdf']:
    fig.savefig(OUT / f'method-lr-curves400.{suffix}', dpi=180)
print(OUT / 'method-lr-curves400.png')
