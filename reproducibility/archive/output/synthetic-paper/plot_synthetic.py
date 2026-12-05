"""Standard Matplotlib figures. Run from this directory with numpy/matplotlib."""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
P=Path(__file__).resolve().parent
rows=json.loads((P/'data/final-results.json').read_text())['rows']
methods=['preference','projected_isotropic']
colors=['tab:blue','tab:green']; labels=['Preference OT (ours)','Isotropic projected OT']
plt.rcdefaults()
plt.rcParams.update({'font.size':10,'pdf.fonttype':42,'ps.fonttype':42})
def points(w,c,m):
 rr=[r for r in rows if (r['world'],r['condition'],r['spec']['method'])==(w,c,m)]
 return np.array([[np.mean([r['test']['normalized_preservation_error'] for r in rr if r['spec']['lambda']==l]),100*np.mean([r['test']['teacher_gap_closed'] for r in rr if r['spec']['lambda']==l]),l] for l in sorted(set(r['spec']['lambda'] for r in rr))])
def frontier(a):
 out=[];best=-np.inf
 for p in sorted(a,key=lambda p:(p[0],-p[1])):
  if p[1]>best:out.append(p);best=p[1]
 return np.array(out)
def draw(ax,w,c,title):
 for m,col,mark in zip(methods,colors,['o','s']):
  a=points(w,c,m);f=frontier(a)
  ax.scatter(a[:,0],a[:,1],color=col,marker=mark,s=18,alpha=.25)
  ax.plot(f[:,0],f[:,1],color=col,marker=mark,markersize=4,linewidth=1.5)
 ax.set_title(title);ax.set_xlabel('Normalized preservation error');ax.set_ylabel('Teacher utility gap closed (%)');ax.grid(alpha=.2)
def save(f,name):
 for ext in ['pdf','png']:f.savefig(P/'figures'/f'{name}.{ext}',dpi=200,bbox_inches='tight')
 plt.close(f)
handles=[Line2D([],[],color=c,marker=m,label=l) for c,m,l in zip(colors,['o','s'],labels)]
f,axs=plt.subplots(1,2,figsize=(9.4,3.7),layout='constrained')
for ax in axs:draw(ax,'styles3_rank8','learned','')
a=np.concatenate([points('styles3_rank8','learned',m) for m in methods])
axs[0].set(xscale='log',xlim=(a[:,0].min()*.8,a[:,0].max()*1.2),ylim=(min(0,a[:,1].min()-3),max(100,a[:,1].max()+3)),title='Full sweep')
axs[1].set(xlim=(.06,.25),ylim=(55,85),title='Moderate-preservation regime (zoom)')
axs[0].legend(handles=handles,fontsize=8,loc='lower right')
for l in [.1,1,3]:
 p=a[:19][np.isclose(a[:19,2],l)][0]
 if .06<=p[0]<=.25 and 55<=p[1]<=85:axs[1].annotate(r'$\lambda='+f'{l:g}'+r'$',p[:2],xytext=(5,6),textcoords='offset points',fontsize=8,color=colors[0])
save(f,'synthetic_main')
for name,cells,ncols in [
 ('synthetic_styles',[(f'styles{m}_rank8','learned',f'{m} style modes') for m in [3,8,16,32]],2),
 ('synthetic_ranks',[(f'styles3_rank{r}','learned',f'True rank $r={r}$') for r in [2,4,8,16]],2),
 ('synthetic_rewards',[('styles3_rank8','learned','Learned reward')]+[('styles3_rank8',f'oracle_noise{s:g}','Exact reward' if s==0 else f'Corruption $\\sigma={s:g}$') for s in [0,.1,.25,.5,1]],3)]:
 f,axs=plt.subplots(2,ncols,figsize=(9.4,6.4),layout='constrained')
 aa=np.concatenate([points(w,c,m) for w,c,_ in cells for m in methods])
 for ax,(w,c,t) in zip(axs.flat,cells):
  draw(ax,w,c,t);ax.set(xscale='log',xlim=(aa[:,0].min()*.8,aa[:,0].max()*1.2),ylim=(min(0,aa[:,1].min()-3),max(100,aa[:,1].max()+3)))
 axs.flat[0].legend(handles=handles,fontsize=7,loc='lower right');save(f,name)
# Broader, earlier benchmark: keep its original candidate grid separate.
old=json.loads((P/'data/historical-means.json').read_text())
series=[('preference',400,'Preference OT (ours)','tab:blue','o'),('projected_isotropic',400,'Isotropic projected OT','tab:green','s'),('euclidean',400,'Euclidean OT + shared penalty','tab:orange','^'),('euclidean_full',400,'Euclidean OT + full penalty','goldenrod','v'),('reward_full',400,'Reward + full penalty','black','X'),('sft',400,'Teacher SFT','tab:brown','P'),('routing',0,'Teacher routing','tab:gray','D'),('dpo',4000,'DPO (4,000 updates)','tab:purple','<'),('dpo',8000,'DPO (8,000 updates)','tab:pink','>')]
f,axs=plt.subplots(1,2,figsize=(9.4,4.7),layout='constrained');hh=[];allp=[]
for m,step,label,col,mk in series:
 rr=[r for r in old if r['method']==m and r['step']==step and (r['lr']==.0003 or m=='routing')]
 if not rr:continue
 a=np.array([[r['style_error'],r['reward_pct']] for r in rr]);allp.extend(a.tolist());ff=frontier(a)
 for ax in axs:
  ax.scatter(*a.T,s=18,marker=mk,color=col,alpha=.45);ax.plot(*ff.T,color=col,marker=mk,markersize=3,linewidth=1)
 hh.append(Line2D([],[],color=col,marker=mk,label=label))
for ax in axs:ax.set(xlabel='Normalized preservation error',ylabel='Teacher utility gap closed (%)');ax.grid(alpha=.2)
a=np.array(allp);axs[0].set(xscale='symlog',xlim=(0,a[:,0].max()*1.15),ylim=(min(0,a[:,1].min()-5),max(100,a[:,1].max()+5)),title='Full benchmark (symlog x-axis)');axs[0].set_xscale('symlog',linthresh=.01)
axs[1].set(xlim=(.03,.3),ylim=(0,100),title='Preservation-focused view (zoom)')
f.legend(handles=hh,loc='outside lower center',ncol=3,fontsize=7);save(f,'synthetic_benchmarks')
# Individual seeds preserve visibility of variation, without ambiguous frontier bands.
for group,cells in [('seeds',[(w,c) for w,c in dict.fromkeys((r['world'],r['condition']) for r in rows)])]:
 for w,c in cells:
  f,axs=plt.subplots(2,2,figsize=(9.4,6.4),layout='constrained')
  for s,ax in enumerate(axs.flat):
   for m,col,mk in zip(methods,colors,['o','s']):
    rr=[r for r in rows if (r['world'],r['condition'],r['seed'],r['spec']['method'])==(w,c,s,m)]
    a=np.array([[r['test']['normalized_preservation_error'],100*r['test']['teacher_gap_closed']] for r in rr]);ff=frontier(a)
    ax.scatter(*a.T,s=15,color=col,alpha=.25,marker=mk);ax.plot(*ff.T,color=col,marker=mk,markersize=3)
   ax.set(title=f'Seed {s}',xscale='log',xlabel='Normalized preservation error',ylabel='Teacher utility gap closed (%)');ax.grid(alpha=.2)
  axs.flat[0].legend(handles=handles,fontsize=7);save(f,f'seeds_{w}_{c}')
print('Saved standard Matplotlib plots.')
