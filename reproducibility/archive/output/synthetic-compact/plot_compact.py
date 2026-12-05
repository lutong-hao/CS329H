from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
P=Path(__file__).resolve().parent
r=json.loads((P/'matched-error-interpolation.json').read_text())
s='''\\begin{tabular}{@{}lrr@{}}
\\toprule
& \\multicolumn{2}{c}{$\\Delta$ gap closed (pp)} \\\\
Setting & $E_\\perp=.05$ & $E_\\perp=.10$ \\\\
\\midrule
'''
for x in r:
 if x['target']!=.1:continue
 w,c=x['world'],x['condition'];M,rank=w.replace('styles','').split('_rank')
 name=('Baseline' if (M,rank)==('3','8') else (f'$M={M}$' if rank=='8' else f'$r=k={rank}$')) if c=='learned' else ('Exact reward' if c=='oracle_noise0' else r'$\sigma='+c.replace('oracle_noise','')+'$')
 v=[100*(a-b) for a,b in x['per_seed']];mu=np.mean(v);sd=np.std(v,ddof=1)
 small=next(y for y in r if (y['world'],y['condition'],y['target'])==(w,c,.05));assert small['means'] is not None
 diff=100*(small['means'][0]-small['means'][1])
 if name in ['$r=k=2$','Exact reward']:s+='\\midrule\n'
 s+=f'{name} & ${diff:+.1f}$ & ${mu:+.1f}\\,\\pm\\,{sd:.1f}$ \\\\\n'
s+='\\bottomrule\n\\end{tabular}\n';(P/'compact_table.tex').write_text(s)
pts=json.loads((P/'mean-points.json').read_text())
plt.rcdefaults();plt.rcParams.update({'font.size':8,'pdf.fonttype':42})
f,ax=plt.subplots(figsize=(2.85,2.55),layout='constrained')
for m,col,mk,label in [('preference','tab:blue','o','Preference OT (ours)'),('projected_isotropic','tab:green','s','Isotropic projected OT')]:
 a=np.array([[x['error'],100*x['gap_closed'],x['penalty']] for x in pts if (x['world'],x['condition'],x['method'])==('styles3_rank8','learned',m)])
 front=[];best=-np.inf
 for v in sorted(a,key=lambda v:(v[0],-v[1])):
  if v[1]>best:front.append(v);best=v[1]
 q=np.array(front)
 ax.scatter(a[:,0],a[:,1],color=col,marker=mk,s=10,alpha=.25)
 ax.plot(q[:,0],q[:,1],color=col,marker=mk,ms=3,lw=1.3,label=label)
 if m=='preference':
  v=a[np.isclose(a[:,2],.1)][0];ax.annotate(r'$\lambda=0.1$',v[:2],xytext=(1,7),textcoords='offset points',fontsize=7,color=col)
ax.set(xlim=(.05,.25),ylim=(40,85),xlabel=r'Preservation error $E_\perp$',ylabel='Teacher utility gap closed (%)')
ax.set_xticks([.05,.1,.15,.2,.25]);ax.set_yticks([40,50,60,70,80]);ax.grid(alpha=.2)
ax.legend(loc='lower right',fontsize=6.5,handlelength=1.3)
for ext in ['pdf','png']:f.savefig(P/'figures'/f'synthetic_compact.{ext}',dpi=250,bbox_inches='tight')
