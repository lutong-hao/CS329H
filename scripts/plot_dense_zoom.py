"""Reframe the latest plotted snapshot without changing data or fitted settings."""
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from plot_dense_snapshot import SERIES

OUT = Path(__file__).resolve().parents[1] / 'output/overnight64/update-20261118-0300'
rows = json.loads((OUT / 'paired-means.json').read_text())
visible = [r for r in rows if r['style_error'] >= .03]
lo, hi = min(r['reward_pct'] for r in visible), max(r['reward_pct'] for r in visible)
pad = .025 * (hi - lo)
xmax = max(r['style_error'] for r in visible) * 1.04
fig, axes = plt.subplots(1, 2, figsize=(14, 7), sharex=True, sharey=True)
fig.subplots_adjust(left=.07, right=.98, top=.72, bottom=.13, wspace=.13)
fig.suptitle('Reward–style comparison · style error ≥ 0.03',
             x=.07, y=.975, ha='left', fontsize=20, fontweight='bold')
fig.text(.07, .916, '64 dimensions · four-seed means · OT/SFT: 400 updates · DPO: 4,000 updates', fontsize=12)
handles = []
for method, lr, label, color, marker in SERIES:
    rr = [r for r in rows if r['method'] == method and r['lr'] == lr]
    if not rr:
        continue
    rr.sort(key=lambda r: r['parameter'] or 0, reverse=method != 'routing')
    xs, ys = [r['style_error'] for r in rr], [r['reward_pct'] for r in rr]
    handles.append(Line2D([], [], color=color, lw=2, label=label))
    if len(rr) > 1:
        axes[0].plot(xs, ys, color=color, lw=2.1)
    else:
        axes[0].scatter(xs, ys, color=color, marker=marker, s=44)
    axes[1].scatter(xs, ys, color=color, marker=marker, s=38,
                    edgecolors='white', linewidths=.35, zorder=3)
fig.legend(handles=handles, loc='upper left', bbox_to_anchor=(.062, .865),
           frameon=False, ncol=3, fontsize=10, handlelength=3)
for ax, title in zip(axes, ['Parameter curves', 'Measured points']):
    ax.set(xscale='log', xlim=(.03, xmax), ylim=(lo-pad, hi+pad),
           xlabel='Normalized style error (log scale; lower is better)')
    ax.set_xticks([.03, .05, .1, .2, .5, 1], ['.03', '.05', '.1', '.2', '.5', '1'])
    ax.grid(alpha=.16)
    ax.spines[['top', 'right']].set_visible(False)
    ax.set_title(title, loc='left', fontweight='bold')
axes[0].set_ylabel('Teacher reward gap closed (%)')
fig.text(.07, .035, 'Nov 18, 3:00 a.m. Pacific snapshot · same data, tighter axes · added baselines still pending', fontsize=10)
for ext in ['png', 'pdf']:
    fig.savefig(OUT / f'curves-from-003.{ext}', dpi=180)
print(f'Reward limits: {lo-pad:.2f}–{hi+pad:.2f}; style limits: 0.03–{xmax:.3f}')
