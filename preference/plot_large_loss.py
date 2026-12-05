"""Export the observed training-loss series and separately labeled evaluations."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);a=p.parse_args()
rows=[json.loads(line) for line in (a.root/'steps.jsonl').read_text().splitlines()]
rows.sort(key=lambda r:r['step'])
assert len({r['step'] for r in rows})==len(rows)
x=np.array([r['step'] for r in rows]);loss=np.array([r['train_loss'] for r in rows])
curve=json.loads((a.root/'curve.json').read_text())
probe=[r for r in curve if 'validation_probe' in r]
full=[r for r in curve if 'full_validation' in r]
fig,ax=plt.subplots(figsize=(11.5,5.6),facecolor='white')
ax.plot(x,loss,color='#aebac9',lw=.8,alpha=.65,label='Training: each 32-comparison batch')
ax.plot(x[49:],np.convolve(loss,np.ones(50)/50,mode='valid'),color='#2166ac',lw=2.6,label='Training: trailing 50-update mean')
ax.plot([r['step'] for r in probe],[r['validation_probe']['loss'] for r in probe],
        color='#c45d16',marker='s',ms=5,ls='--',lw=1.5,label='Validation probe: fixed 256 comparisons')
if full:
    ax.scatter([r['step'] for r in full],[r['full_validation']['loss'] for r in full],
               marker='D',s=75,c='#187b57',edgecolors='white',linewidths=.8,zorder=5,label='Full validation: 6,000 comparisons')
ax.set(xlabel='Optimizer update',ylabel='Pairwise binary cross-entropy loss',xlim=(0,x[-1]+10))
ax.set_title(f'Training loss through update {x[-1]}',fontsize=16,pad=28)
ax.text(.5,1.025,f'{x[-1]*32:,} comparisons processed · {rows[-1]["epoch"]:.1%} of the first epoch',transform=ax.transAxes,ha='center',fontsize=11,color='#555555')
ax.legend(loc='upper right',fontsize=8.5)
ax.grid(alpha=.18);ax.spines[['top','right']].set_visible(False)
fig.text(.5,.045,f'First 50 updates: {loss[:50].mean():.4f}  →  final 50 updates: {loss[-50:].mean():.4f}',ha='center',fontsize=11)
fig.text(.5,.009,'Training uses changing batches with dropout; validation uses fixed sets without dropout. Dashed lines connect measured probe points.',ha='center',fontsize=8.5,color='#555555')
fig.tight_layout(rect=(0,.075,1,1))
fig.savefig(a.root/'training-loss.png',dpi=170)
fig.savefig(a.root/'training-loss.pdf')
print(json.dumps(dict(updates=int(x[-1]),first_50_loss=float(loss[:50].mean()),final_50_loss=float(loss[-50:].mean()),full_validation=full),indent=2))
