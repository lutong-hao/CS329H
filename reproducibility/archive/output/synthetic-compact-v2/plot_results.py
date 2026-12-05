from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
P=Path(__file__).resolve().parent
rows=json.loads((P/'historical-means.json').read_text())
series=[('preference',400,'Preference OT (ours)','tab:blue','o'),('projected_isotropic',400,'Isotropic projected OT','tab:green','s'),('euclidean',400,'Euclidean OT: shared penalty','tab:orange','^'),('euclidean_full',400,'Euclidean OT: full penalty','goldenrod','v'),('reward_full',400,'Reward: full penalty','black','X'),('sft',400,'Teacher SFT','tab:brown','P'),('routing',0,'Teacher routing (untrained)','tab:gray','D'),('dpo',4000,'Diffusion DPO: 4,000 updates','tab:purple','<'),('dpo',8000,'Diffusion DPO: 8,000 updates','tab:pink','>')]
plt.rcdefaults();plt.rcParams.update({'font.size':8,'pdf.fonttype':42})
f,axs=plt.subplots(1,2,figsize=(7,3.6),layout='constrained');handles=[];allpts=[]
for m,step,label,col,mk in series:
 rr=[r for r in rows if r['method']==m and r['step']==step and (r['lr']==.0003 or m=='routing')]
 assert rr and all(r['n_seeds']==4 for r in rr)
 a=np.array([[r['style_error'],r['reward_pct']] for r in rr]);allpts.extend(a.tolist());front=[];best=-np.inf
 for v in sorted(a,key=lambda v:(v[0],-v[1])):
  if v[1]>best:front.append(v);best=v[1]
 q=np.array(front)
 for ax in axs:
  ax.scatter(*a.T,color=col,marker=mk,s=12,alpha=.35)
  ax.plot(*q.T,color=col,marker=mk,ms=3,lw=1.1)
 handles.append(Line2D([],[],color=col,marker=mk,lw=1,ms=4,label=label))
for ax in axs:
 ax.set(xlabel='Normalized preservation error',ylabel='Teacher utility gap closed (%)');ax.grid(alpha=.2)
a=np.array(allpts)
axs[0].set_xscale('symlog',linthresh=.01)
axs[0].set(xlim=(0,a[:,0].max()*1.2),ylim=(a[:,1].min()-10,a[:,1].max()+12),title='Full range')
axs[0].set_xticks([0,.01,1,100,10000]);axs[0].set_xticklabels(['0',r'$10^{-2}$','1',r'$10^2$',r'$10^4$'])
axs[0].add_patch(Rectangle((.05,0),.2,100,fill=False,edgecolor='.5',linestyle=':',linewidth=.8))
axs[1].set(xlim=(.05,.25),ylim=(0,100),title='Cropped view')
axs[1].set_xticks([.05,.1,.15,.2,.25])
f.legend(handles=handles,loc='outside lower center',ncol=3,fontsize=6.5,handlelength=1.4,columnspacing=1)
for ext in ['pdf','png']:f.savefig(P/'figures'/f'all_methods.{ext}',dpi=220,bbox_inches='tight')
matched=json.loads((P/'matched-error-interpolation.json').read_text())
s=r'''\begin{table}[htbp]
\centering
\small
\caption{\textbf{Ablations at matched preservation error $E_\perp=0.10$.} Entries are mean teacher utility gap closed (\%) across four seeds; gain is ours minus isotropic projected OT in percentage points. Each row changes one factor from the learned-reward baseline (3 styles, rank 8). Values interpolate adjacent measured settings separately within each seed and method; they describe test curves, not validation-selected models.}
\label{tab:synthetic-ablations}
\begin{tabular}{@{}lrrr@{}}
\toprule
Condition & Ours (\%) & Isotropic OT (\%) & Gain (pp) \\
\midrule
'''
for x in matched:
 if x['target']!=.1:continue
 w,c=x['world'],x['condition'];M,rank=w.replace('styles','').split('_rank')
 name=('Baseline: 3 styles, rank 8' if (M,rank)==('3','8') else (f'{M} styles' if rank=='8' else f'Preference rank {rank}')) if c=='learned' else ('Exact reward (no corruption)' if c=='oracle_noise0' else r'Reward corruption $\sigma='+c.replace('oracle_noise','')+'$')
 if name in ['Preference rank 2','Exact reward (no corruption)']:s+='\\midrule\n'
 a,b=np.array(x['means'])*100
 s+=f'{name} & {a:.1f} & {b:.1f} & ${a-b:+.1f}$ \\\\\n'
s+='\\bottomrule\n\\end{tabular}\n\\end{table}\n';(P/'ablation_table.tex').write_text(s)
print('Plotted',len(allpts),'four-seed means across',len(series),'series; table has 12 settings.')
