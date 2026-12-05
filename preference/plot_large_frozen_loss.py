"""Plot observed cached-feature training loss without interpolating missing updates."""
import argparse
import json
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

p = argparse.ArgumentParser()
p.add_argument('--root', type=Path, required=True)
p.add_argument('--ylim',type=float,nargs=2,metavar=('MIN','MAX'),help='Zoom y axis; raw points outside limits are clipped')
p.add_argument('--extra-validation',type=Path,help='Separately evaluated paused checkpoint, without changing training history')
p.add_argument('--running-average',action='store_true',help='Also show the cumulative mean loss over all comparisons seen so far')
a = p.parse_args()
rows = sorted([json.loads(s) for s in (a.root/'steps.jsonl').read_text().splitlines()], key=lambda r:r['step'])
x = np.array([r['step'] for r in rows])
y = np.array([r['train_loss'] for r in rows])
assert len(x) and np.isfinite(y).all() and np.all(np.diff(x)==1)
window = min(50,len(rows))
trend = np.convolve(y, np.ones(window)/window, mode='valid')
weights=np.array([r['train_pairs'] for r in rows],dtype=float)
running=np.cumsum(y*weights)/np.cumsum(weights)
curve = [r for r in json.loads((a.root/'curve.json').read_text()) if 'validation' in r and r['step']<=x[-1]]
if a.extra_validation:
    extra=json.loads(a.extra_validation.read_text())
    assert extra['step']<=x[-1] and extra['validation']['pairs']==1500
    assert extra['step'] not in {r['step'] for r in curve}
    curve=sorted(curve+[extra],key=lambda r:r['step'])
stamp = datetime.fromisoformat(rows[-1]['utc'].replace('Z','+00:00')).astimezone(ZoneInfo('America/Los_Angeles'))
fig,ax=plt.subplots(figsize=(11,5.5),facecolor='white')
ax.plot(x,y,color='#acbacb',alpha=.13 if a.ylim else .65,lw=.6 if a.ylim else .85,label='Individual training batches (32 comparisons)')
ax.plot(x[window-1:],trend,color='#1767ab',lw=2.8,label=f'Training: trailing {window}-update average')
if a.running_average:
    ax.plot(x,running,color='#7a3c98',lw=3,label='Training: cumulative average from update 1')
if curve:
    validation_sizes={r['validation']['pairs'] for r in curve}
    assert len(validation_sizes)==1, 'Do not join different validation sets into one curve'
    validation_pairs=validation_sizes.pop()
    ax.plot([r['step'] for r in curve],[r['validation']['loss'] for r in curve],
            color='#ca6d24',marker='o',ms=7,ls='--',lw=1.5,label=f'Validation: fixed {validation_pairs:,} comparisons')
ax.set(xlabel='Optimizer update',ylabel='Pairwise binary cross-entropy loss',xlim=(0,x[-1]+5))
if a.ylim:
    assert a.ylim[0]<a.ylim[1]
    ax.set_ylim(*a.ylim)
ax.set_title('Frozen SigLIP2 + 55.77M transformer head',fontsize=17,pad=29)
ax.text(.5,1.025,f'Update {x[-1]:,} · {rows[-1]["epoch"]:.2f} epochs completed · {stamp:%b %d, %I:%M %p %Z}',
        transform=ax.transAxes,ha='center',color='#555555',fontsize=10.5)
ax.legend(loc='upper right',fontsize=9,framealpha=.95)
ax.grid(alpha=.18);ax.spines[['top','right']].set_visible(False)
footer=(f'Cumulative average: {running[-1]:.4f}  ·  Latest {window}-update average: {y[-window:].mean():.4f}'
        if a.running_average else f'First {window} updates: {y[:window].mean():.3f}  →  latest {window}: {y[-window:].mean():.3f}')
fig.text(.5,.055,footer,
         ha='center',fontsize=11)
note='Training uses changing batches with dropout; validation uses a fixed set with dropout disabled.'
if a.ylim:note+=' Values outside the displayed y-range are clipped.'
fig.text(.5,.017,note,
         ha='center',fontsize=9,color='#555555')
fig.tight_layout(rect=(0,.085,1,1))
stem='training-loss-running-average' if a.running_average else 'training-loss'
fig.savefig(a.root/(stem+'.png'),dpi=180)
fig.savefig(a.root/(stem+'.pdf'))
summary=dict(update=int(x[-1]),epoch=rows[-1]['epoch'],as_of=stamp.isoformat(),window=window,
             first_window_loss=float(y[:window].mean()),latest_window_loss=float(y[-window:].mean()),
             cumulative_average_loss=float(running[-1]),running_average_shown=a.running_average,y_limits=a.ylim)
(a.root/('running-average-plot-summary.json' if a.running_average else 'loss-plot-summary.json')).write_text(json.dumps(summary,indent=2)+'\n')
print(json.dumps(summary))
