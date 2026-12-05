"""Plot both frozen-head runs, explicitly marking the selected warm start."""
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np


ROOT = Path(__file__).resolve().parents[1] / 'output/preference'
OUT = ROOT / 'large-frozen-60k-v1/results'
SOURCE_STEP = 600
WINDOW = 50


def read_run(path):
    rows = [json.loads(line) for line in (path / 'steps.jsonl').read_text().splitlines()]
    steps = np.array([r['step'] for r in rows])
    loss = np.array([r['train_loss'] for r in rows])
    assert np.isfinite(loss).all() and np.array_equal(steps, np.arange(1, len(rows) + 1))
    curve = json.loads((path / 'curve.json').read_text())
    return rows, steps, loss, curve


old = read_run(ROOT / 'large-frozen-v1')
new = read_run(OUT)
assert len(old[0]) == 700 and len(new[0]) == 1875
assert new[3][0]['step'] == 0 and new[3][0]['initialization']
old_extra = json.loads((ROOT / 'large-frozen-v1/geometry-step700/checkpoint-validation.json').read_text())
assert old_extra['step'] == 700 and all(r['step'] != 700 for r in old[3])
old[3].append(old_extra)

plt.rcParams.update({'font.size': 11, 'axes.labelcolor': '#354052', 'text.color': '#253247',
                     'axes.titleweight': 'bold', 'axes.edgecolor': '#b9c3cf'})
fig, axes = plt.subplots(2, 2, figsize=(14, 8.8), sharex='col', sharey='row',
    gridspec_kw={'width_ratios': [1.2, 2.7], 'height_ratios': [2.5, 1.25]}, facecolor='white')
fig.subplots_adjust(left=.075, right=.98, top=.79, bottom=.17, hspace=.19, wspace=.07)
blue, orange, violet, gray = '#1767ab', '#b96818', '#8d3ba4', '#8b929e'
handles = [Line2D([], [], color=blue, lw=2.6, label='Training: trailing 50-update mean'),
           Line2D([], [], color=orange, marker='o', lw=1.6, label='Earlier validation: 1,500 pairs'),
           Line2D([], [], color=violet, marker='o', lw=1.6, label='Expanded validation: 6,000 pairs'),
           Line2D([], [], color=gray, lw=2.3, ls='--', label='Updates 601–700: not carried forward')]
fig.suptitle('Full training history · 55.77M head + frozen SigLIP2', x=.075, ha='left', y=.975, fontsize=21)
fig.text(.075, .927, 'Earlier training from initialization, followed by the expanded-data run from checkpoint 600.', fontsize=12)
fig.legend(handles=handles, loc='upper left', bbox_to_anchor=(.069,.903), ncol=2,
           frameon=False, columnspacing=2.1, handlelength=2.8, fontsize=10.5)

for col, (rows, x, y, curve) in enumerate((old, new)):
    smooth = np.convolve(y, np.ones(WINDOW) / WINDOW, mode='valid')
    sx = x[WINDOW - 1:]
    val_color = orange if col == 0 else violet
    assert {r['validation']['pairs'] for r in curve} == ({1500} if col == 0 else {6000})
    for row in range(2):
        ax = axes[row, col]
        ax.set_xlim(0, x[-1] + 8)
        ax.grid(axis='y', alpha=.21)
        ax.spines[['top', 'right']].set_visible(False)
        if col == 0:
            ax.axvspan(SOURCE_STEP, x[-1], color='#eff0f2', zorder=0)
            ax.axvline(SOURCE_STEP, color='#596777', lw=1, ls=':')
            used = sx <= SOURCE_STEP
            ax.plot(sx[used], smooth[used], color=blue, lw=2.6, zorder=4)
            tail = sx >= SOURCE_STEP
            ax.plot(sx[tail], smooth[tail], color=gray, lw=2.2, ls='--', zorder=4)
        else:
            ax.plot(sx, smooth, color=blue, lw=2.6, zorder=4)
        if row == 1:
            used = x <= SOURCE_STEP if col == 0 else np.ones(len(x), dtype=bool)
            ax.plot(x[used], y[used], color=blue, alpha=.25, lw=.6, zorder=1)
            if col == 0:
                ax.plot(x[~used], y[~used], color=gray, alpha=.45, lw=.6, zorder=1)
    vx = np.array([r['step'] for r in curve])
    vy = np.array([r['validation']['loss'] for r in curve])
    used_val = vx <= SOURCE_STEP if col == 0 else np.ones(len(vx), dtype=bool)
    axes[0, col].plot(vx[used_val], vy[used_val], color=val_color, marker='o', ms=5,
                      lw=1.6, ls='--', zorder=5)
    if col == 0:
        axes[0, col].plot(vx[vx >= SOURCE_STEP], vy[vx >= SOURCE_STEP], color=gray,
                         marker='o', ms=5, lw=1.3, ls='--', zorder=5)
        axes[0, col].scatter([600], [vy[vx == 600][0]], s=85, facecolors='white',
                             edgecolors=orange, linewidths=2, zorder=6)
        axes[0, col].annotate('Checkpoint 600 reused', xy=(600,.704), xytext=(35,.704),
                              fontsize=9.5, ha='left', va='center',
                              arrowprops={'arrowstyle':'->','color':'#596777','lw':1})
        axes[1, col].set_xticks([0,200,400,600,700])
    else:
        axes[0, col].annotate('Same weights; larger validation set', xy=(0,vy[0]),
            xytext=(100,.692), fontsize=10, color=violet,
            arrowprops={'arrowstyle':'->','color':violet,'lw':1,
                        'connectionstyle':'arc3,rad=.12'})
        axes[1, col].set_xticks([0,400,800,1200,1600,1875])
    axes[0, col].set_ylim(.56,.712)
    axes[1, col].set_ylim(.30,1.16)
    axes[1, col].set_xlabel('Update within this run', labelpad=9)
    axes[0, col].set_title(('Earlier run · 18,000 training pairs' if col == 0 else
                            'Expanded run · 60,000 training pairs'), fontsize=12.5, pad=12)

axes[0,0].set_ylabel('Loss trend · zoomed\nBinary cross-entropy', labelpad=10)
axes[1,0].set_ylabel('Every training batch\nFull loss range', labelpad=10)
fig.text(.075,.095, 'Current checkpoint: 600 earlier updates + 1,875 expanded updates = 2,475 updates in its training history.', fontsize=11)
fig.text(.075,.059, 'Training uses changing batches and dropout. The 50-update mean restarts for the expanded run; the optimizer was reset.', fontsize=10, color='#586374')
fig.text(.075,.032, 'Validation sets differ between panels, so their loss curves are intentionally separate. Gray history is preserved but was not inherited.', fontsize=10, color='#586374')
for suffix in ('png','pdf'):
    fig.savefig(OUT / ('full-training-history.' + suffix), dpi=190)
summary = dict(source_step=600, earlier_run_updates=700, expanded_run_updates=1875,
    inherited_updates=2475, unused_earlier_updates=[601,700],
    comparison_exposures_in_inherited_history=sum(r['train_pairs'] for r in old[0][:600]) + sum(r['train_pairs'] for r in new[0]),
    smoothing_window=WINDOW, validation_sizes=[1500,6000], all_raw_batches_shown=True,
    earlier_first_50_loss=float(old[2][:50].mean()),
    earlier_source_last_50_loss=float(old[2][550:600].mean()),
    expanded_first_50_loss=float(new[2][:50].mean()), expanded_last_50_loss=float(new[2][-50:].mean()))
(OUT / 'full-training-history.json').write_text(json.dumps(summary, indent=2)+'\n')
print(json.dumps(summary))
