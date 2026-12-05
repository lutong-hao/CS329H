import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
P=Path(__file__).resolve().parent
rows=json.loads((P/'collected/results/gradient-probe/records.json').read_text())
fig,axes=plt.subplots(1,3,figsize=(13,4))
colors=['#157f83','#d95d39','#6a4c93','#2c5e9c']
for i,(pid,seed) in enumerate([(0,329),(0,330),(1,329),(1,330)]):
 r=[x for x in rows if (x['prompt_id'],x['seed'])==(pid,seed)]
 x=[z['gradient_steps'] for z in r]
 axes[0].plot(x,[z['components']['negative_reward']['l2'] for z in r],'-o',color=colors[i],label=f'Prompt {pid+1}, seed {seed}')
 axes[1].plot(x,[z['gradient_cosine_to_full'] for z in r],'-o',color=colors[i])
axes[0].set(yscale='log',ylabel='LoRA gradient L2 norm',title='Computed gradients grow with horizon')
axes[0].legend(fontsize=7)
axes[1].set(ylabel='Cosine similarity to computed full gradient',title='Short suffix changes direction',ylim=(-.1,1.05));axes[1].axhline(0,color='gray',lw=.6)
for a in axes[:2]:a.set(xlabel='Backpropagated denoising steps',xticks=[1,2,4,8,10]);a.grid(alpha=.2)
beta_path=P/'collected/results/fitting-control/beta-gradient-scale-control.json'
files=list((P/'collected/results').rglob('beta-gradient-scale-control.json'))
if files:
 r=json.loads(files[0].read_text())['records'];b=[z['beta'] for z in r]
 axes[2].plot(b,[z['raw_gradient_norm']/r[1]['raw_gradient_norm'] for z in r],'-o',label='Raw gradient norm')
 axes[2].plot(b,[z['adam_displacement_l2']/r[1]['adam_displacement_l2'] for z in r],'-o',label='Actual Adam update norm')
 axes[2].set(xscale='log',yscale='log',xlabel='DPO beta',ylabel='Relative to beta=5000',title='Initial raw scale is not update size');axes[2].legend(fontsize=8);axes[2].grid(alpha=.2)
fig.suptitle('Fresh SD1.5 LoRA, FP32, L4 • 2 prompts × 2 seeds • not a trained-checkpoint audit',fontsize=11)
fig.tight_layout();fig.savefig(P/'measured-gradient-controls.png',dpi=180);fig.savefig(P/'measured-gradient-controls.pdf')
