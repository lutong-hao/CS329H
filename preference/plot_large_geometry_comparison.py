"""Compare normalized gradient spectra in identical coordinates and anchors."""
import argparse
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

p=argparse.ArgumentParser()
p.add_argument('--small',type=Path,required=True)
p.add_argument('--large',type=Path,required=True)
p.add_argument('--out',type=Path,required=True)
a=p.parse_args()
small=json.loads(a.small.read_text());large=json.loads(a.large.read_text())
for key in ('manifest_sha256','revision','input_coordinates','feature_shape','anchor_images','anchor_prompts','split','seed','includes_native_branch'):
    assert small['protocol'][key]==large['protocol'][key],key
fig,axes=plt.subplots(1,2,figsize=(11,4.6),layout='constrained')
labels=['3.16M head · selected epoch 3',f"55.77M head · update {large['protocol']['checkpoint_step']}"]
for report,label,color in zip((small,large),labels,('#8a95a5','#1767ab')):
    s=report['spectrum'];values=np.array(s['eigenvalues']);frac=values/values.sum();x=np.arange(1,len(values)+1)
    axes[0].loglog(x,np.maximum(frac,1e-12),label=label,color=color,lw=2)
    axes[1].plot(x,np.array(s['cumulative_energy'])*100,label=label,color=color,lw=2)
axes[0].set(title='Normalized eigenvalue spectrum',xlabel='Eigenvalue rank (log scale)',ylabel='Fraction of total gradient energy (log scale)')
axes[1].set(title='Cumulative reward sensitivity',xlabel='Number of directions',ylabel='Captured gradient energy (%)',ylim=(0,102))
for level in (90,95):axes[1].axhline(level,color='#999999',lw=.7,ls=':',alpha=.8)
for ax in axes:
    ax.spines[['top','right']].set_visible(False);ax.grid(alpha=.15);ax.legend(fontsize=8)
fig.suptitle('Reward-gradient H · same 2,048 image anchors / 1,024 prompts',fontsize=14)
a.out.parent.mkdir(parents=True,exist_ok=True)
fig.savefig(a.out,dpi=180)
fig.savefig(a.out.with_suffix('.pdf'))
summary={}
for report,label in zip((small,large),labels):
    s=report['spectrum'];summary[label]={k:s[k] for k in ('dimensions','participation_ratio','entropy_effective_rank','top1_energy','trace')}
a.out.with_suffix('.json').write_text(json.dumps(summary,indent=2)+'\n')
print(json.dumps(summary,indent=2))
