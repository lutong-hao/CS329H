"""Plot matched-size dataset shifts, keeping feature boundaries separate."""
import argparse
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);a=p.parse_args()
variants=[('attention-tokens','Our attention model · SigLIP tokens'),
          ('pickscore-tokens','PickScore · before final vision block'),
          ('pickscore-pooled','PickScore · pooled image features'),
          ('pickscore-normalized','PickScore · normalized embedding (prompt-only gradient)')]
fig,axes=plt.subplots(4,3,figsize=(15,14))
summary={}
for row,(name,title) in enumerate(variants):
    root=a.root/'results'/name
    result=json.loads((root/'dataset-comparison.json').read_text())
    report=json.loads((root/'report.json').read_text())
    summary[name]={}
    for dataset,key,color in [('Pick-a-Pic','pickapic_spectrum','#2563a6'),('HPDv3','hpdv3_spectrum','#c45d16')]:
        s=result[key];eig=np.array(s['eigenvalues']);norm=eig/eig.sum();x=np.arange(1,len(eig)+1)
        axes[row,0].loglog(x,np.maximum(norm,1e-12),color=color,label=dataset,lw=1.8)
        axes[row,1].plot(x,np.cumsum(norm),color=color,lw=1.8,label=dataset)
        summary[name][dataset]={k:s[k] for k in ['top1_energy','dimensions','participation_ratio','entropy_effective_rank','trace']}
    for key,label,color in [('pickapic_to_hpdv3','Pick-a-Pic basis → new HPDv3','#7c3a9a'),
                            ('hpdv3_to_hpdv3','HPDv3 basis → new HPDv3','#18876e')]:
        values=result['matched_holdout_transfer'][key];keys=sorted(map(int,values))
        axes[row,2].plot(keys,[values[str(k)] for k in keys],marker='o',ms=3,label=label,color=color)
        summary[name][key]=values
    summary[name]['matched_holdout_transfer']=result['matched_holdout_transfer']
    gram=np.load(root/'gram.npy');diag=np.diag(gram)
    cos=np.array([gram[i,i+1]/np.sqrt(diag[i]*diag[i+1]) for i in range(0,len(gram),2)])
    summary[name]['hpdv3_within_prompt_gradient_cosine_mean']=float(cos.mean())
    summary[name]['hpdv3_crossfit']=report['cross_anchor_subspace_check']
    summary[name]['sample_accuracy']=json.loads((root/'sample-accuracy.json').read_text())
    axes[row,0].set(title=title,ylabel='Eigenvalue / trace(H)',xlabel='Eigenvalue index',ylim=(1e-7,1))
    axes[row,1].set(title='Cumulative gradient energy',xlabel='Leading directions',ylabel='Energy fraction',xscale='log',ylim=(0,1.02))
    axes[row,2].set(title='256 basis images → 256 held-out HPDv3 images',xlabel='Source-basis directions',ylabel='Target energy captured',xscale='log',ylim=(0,1.02))
    for ax in axes[row]: ax.grid(alpha=.18);ax.legend(fontsize=8)
    for ax in axes[row,1:]:ax.axhline(.9,color='gray',ls='--',lw=.6)
fig.suptitle('Changing the anchor dataset with reward-model weights fixed',fontsize=18)
fig.text(.5,.015,'512 images / 256 prompts per dataset · two observed images per prompt · uncentered raw reward gradients\nDataset change includes both prompts and images. Finite-sample sensitivity spectra are coordinate-dependent, not intrinsic manifold dimensions.',ha='center',fontsize=10)
fig.tight_layout(rect=(0,.05,1,.97))
fig.savefig(a.root/'dataset-geometry.png',dpi=150)
fig.savefig(a.root/'dataset-geometry.pdf')
(a.root/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
print(json.dumps(summary,indent=2))
