"""Plot recorded training metrics without inventing missing accuracy history."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter, MaxNLocator
import numpy as np

p=argparse.ArgumentParser()
p.add_argument('--root',type=Path,required=True)
a=p.parse_args()
rows=[json.loads(line) for line in (a.root/'steps.jsonl').read_text().splitlines()]
assert len({r['step'] for r in rows})==len(rows), 'Duplicate update IDs'
rows.sort(key=lambda r:r['step'])
curve=json.loads((a.root/'curve.json').read_text())
validation=[r for r in curve if 'validation_probe' in r]
accuracy=[r for r in rows if 'train_accuracy' in r]
assert accuracy, 'No actual training accuracy has been recorded yet'
assert all(0<=r['train_accuracy']<=1 for r in accuracy)
x=np.array([r['step'] for r in rows]);loss=np.array([r['train_loss'] for r in rows])
fig=plt.figure(figsize=(12,8.3),facecolor='white')
gs=fig.add_gridspec(2,2,height_ratios=[1.05,1],hspace=.42,wspace=.25)
ax=fig.add_subplot(gs[0,:]);tr=fig.add_subplot(gs[1,0]);va=fig.add_subplot(gs[1,1])
blue='#2563a6';orange='#c45d16'
ax.plot(x,loss,color='#aab6c5',alpha=.65,lw=.8,label='Training loss, each 32-pair batch')
if len(loss)>=20:
    ax.plot(x[19:],np.convolve(loss,np.ones(20)/20,mode='valid'),color=blue,lw=2.2,label='Training loss, trailing 20 updates')
ax.plot([r['step'] for r in validation],[r['validation_probe']['loss'] for r in validation],
        color=orange,marker='s',ls='--',lw=1.6,label='Validation loss, fixed 256-pair probe')
ax.axhline(np.log(2),color='#777777',ls=':',lw=1,label='Uninformative prediction: 0.693')
ax.set(title='Pairwise preference loss — recorded from update 1',xlabel='Optimizer update',ylabel='Binary cross-entropy')
ax.legend(fontsize=8,loc='upper right',ncol=2)
tx=[r['step'] for r in accuracy];ty=[r['train_accuracy'] for r in accuracy]
if len(tx)>=20:
    tr.plot(tx,ty,color=blue,marker='.',ms=3,alpha=.25,lw=.8,label='Each 32-pair batch')
    tr.plot(tx[19:],np.convolve(ty,np.ones(20)/20,mode='valid'),color=blue,lw=2,label='Trailing 20 updates')
    tr.legend(fontsize=8,loc='lower right')
else:tr.plot(tx,ty,color=blue,marker='o',lw=1.8)
for step,value in zip(tx,ty):
    if len(tx)<=8:tr.annotate(f'{value:.1%}',(step,value),xytext=(0,10),textcoords='offset points',ha='center',fontsize=10)
tr.set(title='Training accuracy — '+('first logged batch' if len(tx)==1 else 'newly recorded batches'),xlabel='Optimizer update',ylabel='Pairwise accuracy',ylim=(.35,.95))
tr.set_xlim(min(tx)-.6,max(tx)+.6)
if len(tx)<=8:tr.set_xticks(tx)
else:tr.xaxis.set_major_locator(MaxNLocator(integer=True))
tr.text(.03,.97,f'Accuracy logging starts at update {min(tx)}\n32 comparisons per point; pre-update, training mode',
        transform=tr.transAxes,va='top',fontsize=9,color='#444444')
vx=[r['step'] for r in validation];vy=[r['validation_probe']['accuracy'] for r in validation]
va.plot(vx,vy,color=orange,marker='s',ls='--',lw=1.8)
for step,value in zip(vx,vy):
    va.annotate(f'{value:.2%}',(step,value),xytext=(0,10),textcoords='offset points',ha='center',fontsize=10)
va.set(title='Validation accuracy — fixed 256-pair probe',xlabel='Optimizer update',ylabel='Pairwise accuracy',ylim=(.35,.95),xlim=(0,max(x)+10))
for axis in [tr,va]:
    axis.yaxis.set_major_formatter(PercentFormatter(1))
    axis.axhline(.5,color='#777777',ls=':',lw=1)
for axis in [ax,tr,va]:
    axis.grid(alpha=.18)
    axis.spines[['top','right']].set_visible(False)
last=rows[-1]
fig.suptitle(f'Large cross-attention head + SigLIP2 LoRA | update {last["step"]} | {last["epoch"]:.1%} of epoch 1',fontsize=15,y=.98)
fig.text(.5,.015,'Training accuracy before logging began is unavailable; loss cannot reconstruct it.\nBatch accuracy uses different training examples at each update. The validation probe is not the full validation or test set.',ha='center',fontsize=9,color='#444444')
fig.subplots_adjust(top=.91,bottom=.12,left=.07,right=.98)
fig.savefig(a.root/'training-progress.png',dpi=170)
fig.savefig(a.root/'training-progress.pdf')
summary=dict(latest=last,training_accuracy_first_step=min(tx),training_accuracy_updates=len(tx),
             first_20_mean_loss=float(loss[:20].mean()),latest_20_mean_loss=float(loss[-20:].mean()),validation_probes=validation)
(a.root/'plot-summary.json').write_text(json.dumps(summary,indent=2)+'\n')
print(json.dumps(summary,indent=2))
