"""Readable points-only comparison at a shared learning rate."""
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import NullFormatter

OUT = Path(__file__).resolve().parents[1] / 'output/overnight64/completed-20261118'
rows = json.loads((OUT / 'paired-means.json').read_text())
rows = [r for r in rows if r['lr'] == .0003 or r['method'] == 'routing']
(OUT / 'single-lr-0003-means.json').write_text(json.dumps(rows, indent=2))
series = [
    ('preference', 400, 'Our preference OT (labels: λ)', '#0072B2', 'o'),
    ('euclidean', 400, 'Euclidean OT + shared penalty', '#D55E00', 's'),
    ('euclidean_full', 400, 'Euclidean OT + full penalty', '#DDAA00', 'v'),
    ('projected_isotropic', 400, 'Isotropic projected OT', '#009E73', 'h'),
    ('reward_full', 400, 'Reward + full penalty', '#252525', 'X'),
    ('sft', 400, 'Teacher SFT', '#A74D27', 'P'),
    ('routing', 0, 'Teacher routing (no training)', '#85909C', 'D'),
    ('dpo', 4000, 'Diffusion DPO · 4,000 updates', '#B03A9B', '^'),
    ('dpo', 8000, 'Diffusion DPO · 8,000 updates', '#B03A9B', 'v'),
]
visible = [r for r in rows if .03 <= r['style_error'] <= 1.55]
low, high = min(r['reward_pct'] for r in visible), max(r['reward_pct'] for r in visible)
pad = .04 * (high - low)
fig, ax = plt.subplots(figsize=(12.5, 8.7))
fig.subplots_adjust(left=.09, right=.975, bottom=.18, top=.72)
fig.suptitle('Reward vs. style preservation', x=.09, y=.97,
             ha='left', fontsize=23, fontweight='bold')
fig.text(.09, .923, 'Learning rate 0.0003 · 64 dimensions · each point averages four seeds', fontsize=12)
handles = []
for method, step, label, color, marker in series:
    rr = [r for r in visible if r['method'] == method and r['step'] == step]
    hollow = method == 'dpo' and step == 8000
    size = 125 if hollow else 86
    ax.scatter([r['style_error'] for r in rr], [r['reward_pct'] for r in rr],
               s=size, marker=marker, facecolors='none' if hollow else color,
               edgecolors=color if hollow else 'white', linewidths=2 if hollow else .8,
               zorder=5 if method in ('preference', 'dpo') else 3)
    handles.append(Line2D([], [], linestyle='none', marker=marker,
                          markerfacecolor='none' if hollow else color,
                          markeredgecolor=color if hollow else 'white',
                          markeredgewidth=1.7 if hollow else .7,
                          markersize=9, label=label))
fig.legend(handles=handles, loc='upper left', bbox_to_anchor=(.083, .886),
           ncol=3, frameon=False, fontsize=10.5, columnspacing=1.8,
           handletextpad=.5, labelspacing=1.0)
ours = sorted([r for r in visible if r['method'] == 'preference' and r['step'] == 400],
              key=lambda r: r['style_error'])
plateau = [r for r in ours if r['parameter'] < 1]
for r in ours:
    if r['parameter'] >= 1:
        label_x, label_y = r['style_error'], r['reward_pct'] + 9
        rotation = 0
    else:
        i = plateau.index(r)
        label_x = math.exp(math.log(.063) + i / (len(plateau)-1) * math.log(.43/.063))
        label_y = 94 if i % 2 == 0 else 109
        rotation = 0
    ax.annotate(f"λ={r['parameter']:.3g}",
                xy=(r['style_error'], r['reward_pct']), xytext=(label_x, label_y),
                fontsize=9, color='#0072B2', ha='center', va='bottom', rotation=rotation,
                arrowprops=dict(arrowstyle='-', color='#0072B2', lw=.75,
                                alpha=.65, shrinkB=6),
                bbox=dict(facecolor='white', edgecolor='none', alpha=.9, pad=1.5),
                zorder=6)
ax.set(xscale='log', xlim=(.03, 1.55), ylim=(low-pad, high+pad),
       xlabel='Normalized style error (log scale; lower is better)',
       ylabel='Teacher reward gap closed (%)')
ax.xaxis.label.set_size(12)
ax.yaxis.label.set_size(12)
ticks = [.03, .05, .1, .2, .5, 1, 1.5]
ax.set_xticks(ticks, ['.03', '.05', '.1', '.2', '.5', '1', '1.5'])
ax.xaxis.set_minor_formatter(NullFormatter())
ax.tick_params(labelsize=11)
ax.grid(axis='y', color='#e4e7eb', linewidth=.8)
ax.grid(axis='x', color='#edf0f3', linewidth=.7)
ax.set_axisbelow(True)
ax.spines[['top', 'right']].set_visible(False)
ax.spines[['left', 'bottom']].set_color('#a5adb5')
fig.text(.09, .078, 'All trained methods: 400 updates, except DPO at 4,000 / 8,000. Colors identify methods; shapes aid comparison.', fontsize=10)
fig.text(.09, .106, 'Blue labels identify preservation penalty λ; values rounded to three significant figures.', fontsize=9.5, color='#0072B2')
fig.text(.09, .044, 'Style range 0.03–1.55. Points outside this view are retained in the data. Direct reward at λ=0 failed in all four seeds.', fontsize=9.5)
for ext in ['png', 'pdf']:
    fig.savefig(OUT / f'points-single-lr-0003-lambda-labeled.{ext}', dpi=200)
print(f'Plotted {len(visible)} points at LR 0.0003, plus the untrained routing control.')
