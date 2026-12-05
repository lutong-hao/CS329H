"""Compare saved small/large head loss histories at matched data exposure."""
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

root=Path(__file__).resolve().parents[1]/'output/preference'
large=root/'large-frozen-v1'
small=json.loads((root/'attention-progress/attention-curve.json').read_text())
steps=sorted([json.loads(s) for s in (large/'steps.jsonl').read_text().splitlines()],key=lambda r:r['step'])
assert all(b['step']==a['step']+1 for a,b in zip(steps,steps[1:]))
exposure=np.cumsum([r['train_pairs'] for r in steps])/18000
by_step={r['step']:float(e) for r,e in zip(steps,exposure)}
loss=np.array([r['train_loss'] for r in steps])
window=min(50,len(loss));smooth=np.convolve(loss,np.ones(window)/window,mode='valid')
val=json.loads((large/'curve.json').read_text())
extra=json.loads((large/'geometry-step700/checkpoint-validation.json').read_text())
if extra['step'] not in {r['step'] for r in val}:val.append(extra)
val=sorted([r for r in val if r['step'] in by_step],key=lambda r:r['step'])
assert all(r['validation']['pairs']==1500 for r in val)
# Original batches contain 64 pairs except the final batch of each 18k epoch.
old_epochs=np.array([(r['step']//282*18000+r['step']%282*64)/18000 for r in small])
new_color,old_color='#1767ab','#c16b22'
fig,axes=plt.subplots(1,2,figsize=(13.2,5.6),gridspec_kw={'width_ratios':[1.25,1]},facecolor='white')
for index,ax in enumerate(axes):
    visible=old_epochs<=exposure[-1] if index==0 else np.ones(len(small),dtype=bool)
    ox=old_epochs[visible]
    ot=np.array([r['train_loss'] for r in small])[visible]
    ov=np.array([r['validation_loss'] for r in small])[visible]
    ax.plot(exposure[window-1:],smooth,c=new_color,lw=2.4,label='55.77M · training (50-update mean)')
    ax.plot([by_step[r['step']] for r in val],[r['validation']['loss'] for r in val],
            c=new_color,lw=1.8,ls='--',marker='o',ms=4.5,label='55.77M · validation')
    ax.plot(ox,ot,c=old_color,lw=2,marker='s',ms=4,label='3.16M · training (logged interval mean)')
    ax.plot(ox,ov,c=old_color,lw=1.8,ls='--',marker='o',ms=4.5,label='3.16M · validation')
    ax.grid(alpha=.18);ax.spines[['top','right']].set_visible(False)
    ax.set(xlabel='Epochs (training comparisons processed ÷ 18,000)',ylabel='Pairwise binary cross-entropy loss')
axes[0].set(title='Same amount of training · zoomed loss axis',xlim=(0,exposure[-1]+.04),ylim=(.54,.71))
axes[1].set(title='Full saved history of the small head',xlim=(0,old_epochs[-1]+.08),ylim=(.50,.71))
axes[1].axvline(exposure[-1],c=new_color,lw=1,ls=':',alpha=.65)
axes[1].text(exposure[-1]+.06,.704,'Large head paused',fontsize=8,color=new_color,va='top')
handles,labels=axes[0].get_legend_handles_labels()
fig.legend(handles,labels,loc='upper center',bbox_to_anchor=(.5,.92),ncol=2,frameon=False,fontsize=9)
fig.suptitle('Frozen SigLIP2 · 55.77M versus 3.16M transformer heads',fontsize=16,y=.995)
fig.text(.5,.058,'Solid = training; dashed = validation on the same 1,500 comparisons. Training averages use different windows.',ha='center',fontsize=9,color='#444444')
fig.text(.5,.023,f'Large head: paused at update {steps[-1]["step"]} ({exposure[-1]:.2f} epochs). No additional training was run for this plot.',ha='center',fontsize=9,color='#444444')
fig.tight_layout(rect=(0,.095,1,.82))
for suffix in ('png','pdf'):fig.savefig(large/f'head-loss-comparison-step700.{suffix}',dpi=180)
print(large/'head-loss-comparison-step700.png')
