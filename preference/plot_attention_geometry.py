"""Plot an empirical reward-gradient spectrum and its sample-size sensitivity."""
import argparse
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

p=argparse.ArgumentParser();p.add_argument('report',type=Path);p.add_argument('--out',type=Path)
a=p.parse_args();r=json.loads(a.report.read_text());out=a.out or a.report.parent/'spectrum.png'
s=r['spectrum'];values=np.array(s['eigenvalues']);fractions=values/values.sum();x=np.arange(1,len(values)+1)
fig,axs=plt.subplots(1,3,figsize=(13,4.2),layout='constrained')
axs[0].semilogy(x,np.maximum(fractions,1e-12),color='#2563eb',lw=1.8)
axs[0].set(title='Eigenvalue distribution',xlabel='Eigenvalue rank',ylabel='Fraction of total gradient energy')
axs[1].plot(x,np.array(s['cumulative_energy'])*100,color='#2563eb',lw=2)
for q,color in ((.9,'#f59e0b'),(.95,'#ef4444'),(.99,'#8b5cf6')):
 k=s['dimensions'][str(q)];axs[1].axhline(q*100,color=color,lw=.8,alpha=.7)
 axs[1].scatter([k],[s['cumulative_energy'][k-1]*100],color=color,s=24,label=f'{q:.0%}: {k} directions')
axs[1].legend(loc='lower right',fontsize=8)
axs[1].set(title='Cumulative reward sensitivity',xlabel='Number of directions',ylabel='Captured gradient energy (%)',ylim=(0,102))
checks=r['sample_size_checks'];ns=sorted(map(int,checks))
for q,color in (('0.9','#f59e0b'),('0.95','#ef4444'),('0.99','#8b5cf6')):
 axs[2].plot(ns,[checks[str(n)]['dimensions'][q] for n in ns],marker='o',color=color,label=f'{float(q):.0%} energy')
axs[2].plot(ns,ns,ls=':',color='#9ca3af',label='Sample rank limit')
axs[2].set(title='Dependence on anchor count',xlabel='Image anchors (2 per prompt)',ylabel='Directions required')
axs[2].legend(fontsize=8)
for ax in axs:
 ax.spines[['top','right']].set_visible(False);ax.grid(alpha=.15)
fig.suptitle(f"Reward-gradient H · saved epoch {r['protocol']['checkpoint_metrics']['epoch']:g} · {r['protocol']['anchor_prompts']} prompts / {r['protocol']['anchor_images']} images",fontsize=13)
fig.savefig(out,dpi=170)
print(out)
