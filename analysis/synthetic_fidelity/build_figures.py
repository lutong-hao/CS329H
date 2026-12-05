"""Matplotlib figures from saved metric JSON/CSV; no model computation."""
import sys,json,csv
from pathlib import Path
import numpy as np
import os
REPO=Path(__file__).resolve().parents[2]
ROOT=Path(os.environ.get('SYNTHETIC_FIDELITY_OUTPUT', str(REPO/'output/synthetic-fidelity-20261205')))
ROOT.mkdir(parents=True, exist_ok=True)
sys.path.insert(0,str(REPO/'paper'))
from plot_style import plt,COLORS as C,grid
from matplotlib.lines import Line2D
from matplotlib.ticker import ScalarFormatter
s=json.loads((ROOT/'oracle_summary.json').read_text());assert s['status']=='verified'
with (ROOT/'paired_raw_endpoints.csv').open() as f:raw=list(csv.DictReader(f))
fig,axes=plt.subplots(1,2,figsize=(7.0,2.65),sharey=True)
for ax,m in zip(axes,[3,8]):
 for method,color,marker in [('preference',C['gradient'],'o'),('projected_isotropic',C['isotropic'],'s')]:
  for source,linestyle in [('learned_teacher','-'),('exact_target','--')]:
   rows=[r for r in raw if r['world']==f'styles{m}_rank8' and r['method']==method and r['source']==source]
   points=[]
   for lam in sorted({float(r['penalty']) for r in rows}):
    rr=[r for r in rows if float(r['penalty'])==lam];assert len(rr)==4
    # Four-seed arithmetic means equal the exactly enumerated bootstrap means.
    points.append([np.mean([float(r['preservation_raw']) for r in rr]),np.mean([float(r['reward']) for r in rr])])
   p=np.array(points);p=p[np.argsort(p[:,0])]
   ax.plot(p[:,0],p[:,1],color=color,ls=linestyle,marker=marker,ms=2.7,lw=1.3)
 cap=next(r['mean_preservation_raw'] for r in s['matched'] if r['world']==f'styles{m}_rank8')
 ax.axvline(cap,c=C['teacher'],ls=':',lw=.8)
 ax.set_title(f'{m} styles: '+('baseline teacher failed gates' if m==3 else 'both generators passed gates'),fontsize=8)
 ax.set_xlabel('Raw preservation error '+r'$D_\perp$')
 ax.ticklabel_format(axis='x',style='sci',scilimits=(-2,-2),useMathText=True)
 ax.set_xlim(cap*.35,cap*3.5);grid(ax)
axes[0].set_ylabel('Mean oracle reward')
handles=[Line2D([],[],color=C['gradient'],marker='o',ms=3,label='Preference OT'),Line2D([],[],color=C['isotropic'],marker='s',ms=3,label='Isotropic OT'),Line2D([],[],color='black',ls='-',label='Learned teacher'),Line2D([],[],color='black',ls='--',label='Exact target sampler')]
fig.legend(handles=handles,loc='lower center',bbox_to_anchor=(.5,-.015),ncol=4,frameon=False)
fig.subplots_adjust(left=.09,right=.98,bottom=.26,top=.87,wspace=.15)
for ext in ['pdf','png']:fig.savefig(ROOT/f'oracle_raw_tradeoff.{ext}',dpi=240)
plt.close(fig)
# Paired method difference, with exactly centered bootstrap intervals.
fig,axes=plt.subplots(1,2,figsize=(6.3,2.3),sharey=True)
for ax,m in zip(axes,[3,8]):
 for j,(source,col) in enumerate([('learned_teacher',C['teacher']),('exact_target',C['gradient'])]):
  r=next(x for x in s['matched'] if x['world']==f'styles{m}_rank8' and x['teacher_source']==source)['gain_pp']
  lo,hi=r['ci95_normal'];mu=r['mean'];assert abs((lo+hi)/2-mu)<1e-12
  ax.errorbar(j,mu,yerr=(hi-lo)/2,fmt='o',color=col,capsize=3,ms=4)
 ax.axhline(0,color='gray',ls=':',lw=.8);ax.set_title(f'{m} styles');ax.set_xticks([0,1],['Learned teacher','Exact target']);ax.set_xlim(-.45,1.45);grid(ax,'y')
axes[0].set_ylabel('Preference minus isotropic OT (pp)')
fig.tight_layout()
for ext in ['pdf','png']:fig.savefig(ROOT/f'oracle_paired_gain.{ext}',dpi=240)
plt.close(fig)
print('Generated Python figures from verified remote raw endpoints')
