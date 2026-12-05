"""Plot normalized reward-gradient spectra; distinct feature spaces are labeled."""
import argparse
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

p=argparse.ArgumentParser()
p.add_argument('--root',type=Path,required=True)
p.add_argument('--siglip',type=Path,required=True)
a=p.parse_args()
reports={name:json.loads((a.root/'anchors-1024'/name/'report.json').read_text())
         for name in ['imagereward-tokens','pickscore-tokens','pickscore-pooled','pickscore-normalized']}
siglip=json.loads(a.siglip.read_text())['sample_size_checks']['1024']
fig,axes=plt.subplots(2,2,figsize=(13,9))
groups=[[
    ('Our SigLIP attention: output tokens',siglip,'#087e8b'),
    ('ImageReward: output image tokens',reports['imagereward-tokens']['spectrum'],'#8f3985'),
    ('PickScore: before final vision block',reports['pickscore-tokens']['spectrum'],'#d97614')],
    [('PickScore: before final vision block',reports['pickscore-tokens']['spectrum'],'#d97614'),
     ('PickScore: pooled, before projection',reports['pickscore-pooled']['spectrum'],'#295ea6'),
     ('PickScore: normalized joint embedding',reports['pickscore-normalized']['spectrum'],'#729b35')]]
summary={}
for row,group in enumerate(groups):
    for label,s,color in group:
        eig=np.array(s['eigenvalues']);normalized=eig/eig.sum();x=np.arange(1,len(eig)+1)
        axes[row,0].loglog(x,np.maximum(normalized,1e-12),color=color,lw=2,label=label)
        axes[row,1].plot(x,np.cumsum(normalized),color=color,lw=2,label=label)
        summary[label]={k:s[k] for k in ['top1_energy','top10_energy','participation_ratio','entropy_effective_rank','dimensions']}
    axes[row,0].set(xlabel='Eigenvalue index',ylabel='Eigenvalue / trace(H)',ylim=(1e-7,1))
    axes[row,1].set(xlabel='Number of leading directions',ylabel='Fraction of gradient energy',xscale='log',ylim=(0,1.02))
    for energy in [.9,.95]:
        axes[row,1].axhline(energy,color='#a1a1aa',ls='--',lw=.7)
    for ax in axes[row]:
        ax.grid(True,alpha=.18);ax.legend(fontsize=8,loc='best')
axes[0,0].set_title('Model comparison in labeled token spaces')
axes[0,1].set_title('Cumulative sensitivity')
axes[1,0].set_title('PickScore: effect of the feature boundary')
axes[1,1].set_title('The same trained score, three coordinate choices')
fig.suptitle('Reward-gradient eigenspectra on 1,024 shared anchors',fontsize=17,y=.99)
fig.text(.5,.025,'H = mean(g gᵀ), uncentered scalar-reward gradients • 512 prompts, two observed images each\nSpectra depend on layer and coordinates; finite-anchor effective rank is not intrinsic image-manifold dimension.',ha='center',fontsize=10)
fig.tight_layout(rect=(0,.065,1,.96))
fig.savefig(a.root/'spectrum-comparison.png',dpi=170)
fig.savefig(a.root/'spectrum-comparison.pdf')
(a.root/'comparison-summary.json').write_text(json.dumps(summary,indent=2)+'\n')
print(json.dumps(summary,indent=2))
