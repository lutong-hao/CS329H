import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator,FuncFormatter,NullFormatter
P=Path(__file__).resolve().parent
rows=json.loads((P/'updated-means.json').read_text())
# Requested display exclusions only; source metrics remain unchanged.
rows=[r for r in rows if not (r['method']=='dpo' and r['step']==8000 and r['lr']==.0003 and r['parameter']==100)]
series=[('preference',400,'Preference OT (ours)','tab:blue','o'),('projected_isotropic',400,'Isotropic projected OT','tab:green','s'),('euclidean',400,'Euclidean OT: shared penalty','tab:orange','^'),('euclidean_full',400,'Euclidean OT: full penalty','goldenrod','v'),('reward_full',400,'Reward: full penalty','black','X'),('sft',400,'Teacher SFT','tab:brown','P'),('routing',0,'Teacher routing (untrained)','tab:gray','D'),('dpo',4000,'Diffusion DPO: 4,000 updates','tab:purple','<'),('dpo',8000,'Diffusion DPO: 8,000 updates','tab:pink','>')]
series=[s for s in series if s[0] not in ('euclidean_full','routing','reward_full','sft') and not (s[0]=='dpo' and s[1]==4000)]
plt.rcdefaults();plt.rcParams.update({'font.size':10,'pdf.fonttype':42})
def plot(ax,wide):
 handles=[]
 for m,step,label,col,mk in series:
  rr=[r for r in rows if r['method']==m and r['step']==step and (r['lr']==.0003 or m=='routing')]
  a=np.array([[r['style_error'],r['reward_pct']] for r in rr]);out=[];best=-np.inf
  for v in sorted(a,key=lambda v:(v[0],-v[1])):
   if v[1]>best:out.append(v);best=v[1]
  q=np.array(out)
  ax.scatter(*a.T,color=col,marker=mk,s=22,alpha=.35)
  ax.plot(*q.T,color=col,marker=mk,ms=4,lw=1.5)
  if m=='dpo' and not wide:
   for r in rr:
    if r['parameter'] in [20,50,75]:
     ax.annotate(r'$\beta='+f"{r['parameter']:g}"+'$',(r['style_error'],r['reward_pct']),xytext=(5,4),textcoords='offset points',fontsize=8,color='#a52d8a')
  handles.append(Line2D([],[],color=col,marker=mk,label=label,lw=1.5,ms=5))
 ax.set(xscale='log',xlim=(.01 if wide else .05,200 if wide else 1.2),ylim=(0,125),xlabel='Normalized preservation error (log scale)',ylabel='Teacher utility gap closed (%)')
 ticks=[.01,.1,1,10,100] if wide else [.05,.1,.2,.5,1]
 ax.xaxis.set_major_locator(FixedLocator(ticks));ax.xaxis.set_major_formatter(FuncFormatter(lambda x,pos:f'{x:g}'));ax.xaxis.set_minor_formatter(NullFormatter())
 ax.grid(alpha=.2)
 if True:ax.axhline(100,color='.5',lw=.8,ls=':')
 return handles
for wide,name in [(True,'wide_log_selected_results'),(False,'cropped_log_selected_results')]:
 f,ax=plt.subplots(figsize=(5.3,4.8),layout='constrained');handles=plot(ax,wide)
 ax.set_title('Wide view: updated DPO sweep' if wide else 'Cropped view: updated DPO sweep')
 f.legend(handles=handles,loc='outside lower center',ncol=2,fontsize=7.5,handlelength=1.3,columnspacing=1)
 for ext in ['pdf','png']:f.savefig(P/f'{name}.{ext}',dpi=220,bbox_inches='tight')
 plt.close(f)

f,axs=plt.subplots(1,2,figsize=(10.6,4.7),layout='constrained')
for ax,wide in zip(axs,[True,False]):
 handles=plot(ax,wide)
 ax.set_title('Wide view' if wide else 'Cropped view')
f.legend(handles=handles,loc='outside lower center',ncol=3,fontsize=8)
for ext in ['pdf','png']:f.savefig(P/f'selected_pareto_comparison.{ext}',dpi=220,bbox_inches='tight')
