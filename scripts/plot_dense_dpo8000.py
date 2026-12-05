"""Add saved four-seed DPO 8k endpoints to the existing 4k comparison."""
import json
import argparse
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from plot_dense_snapshot import SERIES

ROOT = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser()
parser.add_argument('--data', type=Path, help='Already merged four-seed means, including both DPO cutoffs')
parser.add_argument('--stamp', default='')
parser.add_argument('--completed', action='store_true')
args = parser.parse_args()
OUT = args.data.parent if args.data else ROOT / 'output/overnight64/update-20261118-0300'
rows = json.loads((args.data or OUT / 'paired-means.json').read_text())
old = [] if args.data else json.loads((ROOT / 'output/overnight64/plots-20261118/paired-means.json').read_text())
for r in old:
    if r['method'] == 'dpo' and r['step'] == 8000:
        assert r['n_seeds'] == 4
        rows.append(dict(method='dpo', lr=r['lr'], step=8000,
                         parameter=r['value'], style_error=r['style_error'],
                         reward_pct=r['reward_gap_closed_pct'],
                         style_sd=r['style_sd'], reward_pct_sd=r['reward_pct_sd'], n_seeds=4))
assert sum(r['method'] == 'dpo' and r['step'] == 8000 for r in rows) == 8
(OUT / 'paired-means-with-dpo8000.json').write_text(json.dumps(rows, indent=2))

series = []
for method, lr, label, color, marker in SERIES:
    series.append((method, lr, 4000 if method == 'dpo' else None,
                   label + ' · 4k' if method == 'dpo' else label, color, marker))
series += [('dpo', .0001, 8000, 'DPO · LR 0.0001 · 8k', '#2676c8', 'v'),
           ('dpo', .0003, 8000, 'DPO · LR 0.0003 · 8k', '#20284e', 'v')]

for full in [False, True]:
    xmin = .03
    xmax = max(r['style_error'] for r in rows if full or r['style_error'] < 2) * 1.04
    visible = [r for r in rows if xmin <= r['style_error'] <= xmax]
    lo, hi = min(r['reward_pct'] for r in visible), max(r['reward_pct'] for r in visible)
    pad = .025 * (hi - lo)
    fig, axes = plt.subplots(1, 2, figsize=(15, 7.8), sharex=True, sharey=True)
    fig.subplots_adjust(left=.07, right=.98, top=.65, bottom=.17, wspace=.13)
    fig.suptitle('Reward–style comparison · DPO at 4,000 and 8,000 updates',
                 x=.07, y=.975, ha='left', fontsize=19, fontweight='bold')
    fig.text(.07, .922, '64 dimensions · means across seeds 0–3 · non-DPO training: LR 0.0003, 400 updates', fontsize=12)
    handles = []
    for method, lr, step, label, color, marker in series:
        rr = [r for r in rows if r['method'] == method and r['lr'] == lr
              and (step is None or r['step'] == step)]
        if not rr:
            continue
        rr.sort(key=lambda r: r['parameter'] or 0, reverse=method != 'routing')
        xs, ys = [r['style_error'] for r in rr], [r['reward_pct'] for r in rr]
        handles.append(Line2D([], [], color=color, lw=2, marker=marker, markersize=5, label=label))
        if len(rr) > 1:
            axes[0].plot(xs, ys, color=color, lw=2.1)
        else:
            axes[0].scatter(xs, ys, color=color, marker=marker, s=44)
        axes[1].scatter(xs, ys, color=color, marker=marker, s=43,
                        edgecolors='white', linewidths=.35, zorder=3)
    fig.legend(handles=handles, loc='upper left', bbox_to_anchor=(.062, .879),
               frameon=False, ncol=3, fontsize=10, handlelength=2.6)
    for ax, title in zip(axes, ['Parameter curves', 'Measured points']):
        ax.set(xscale='log', xlim=(xmin, xmax), ylim=(lo-pad, hi+pad),
               xlabel='Normalized style error (log scale; lower is better)')
        ticks = [.03, .1, .3, 1, 3, 10, 30, 100] if full else [.03, .05, .1, .2, .5, 1, 1.5]
        ticks = [v for v in ticks if v <= xmax]
        ax.set_xticks(ticks, [f'{v:g}' for v in ticks])
        ax.grid(alpha=.16)
        ax.spines[['top', 'right']].set_visible(False)
        ax.set_title(title, loc='left', fontweight='bold')
    axes[0].set_ylabel('Teacher reward gap closed (%)')
    fig.text(.07, .095, 'Lines connect tested λ/β settings; no smoothing. Only complete four-seed settings. ' + args.stamp, fontsize=9)
    outside = [r for r in rows if r['style_error'] > xmax]
    status_note = ('Sweep complete; direct reward at λ=0 failed in all four seeds.' if args.completed
                   else 'Added baselines still in progress.')
    note = (f'{len(outside)} high-style-error settings outside this zoom; see full-range figure. '
            if not full else 'Full right-hand range includes all high-style-error settings. ') + status_note
    fig.text(.07, .052, note, fontsize=10)
    name = 'curves-from-003-with-dpo8000' + ('-full-range' if full else '')
    for ext in ['png', 'pdf']:
        fig.savefig(OUT / f'{name}.{ext}', dpi=180)
    plt.close(fig)
    print(f'{name}: x={xmin:.3f}–{xmax:.3f}, y={lo-pad:.2f}–{hi+pad:.2f}')
