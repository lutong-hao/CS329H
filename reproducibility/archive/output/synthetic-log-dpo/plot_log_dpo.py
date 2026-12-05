import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator,FuncFormatter,NullFormatter
P=Path(__file__).resolve().parent
rows=json.loads((P/'historical-means.json').read_text())
series=[('preference',400,'Preference OT (ours)','tab:blue','o'),('projected_isotropic',400,'Isotropic projected OT','tab:green','s'),('euclidean',400,'Euclidean OT: shared penalty','tab:orange','^'),('euclidean_full',400,'Euclidean OT: full penalty','goldenrod','v'),('reward_full',400,'Reward: full penalty','black','X'),('sft',400,'Teacher SFT','tab:brown','P'),('routing',0,'Teacher routing (untrained)','tab:gray','D'),('dpo',4000,'Diffusion DPO: 4,000 updates','tab:purple','<'),('dpo',8000,'Diffusion DPO: 8,000 updates','tab:pink','>')]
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
  handles.append(Line2D([],[],color=col,marker=mk,label=label,lw=1.5,ms=5))
 ax.set(xscale='log',xlim=(.05,1.2 if wide else .25),ylim=(0,125 if wide else 100),xlabel='Normalized preservation error (log scale)',ylabel='Teacher utility gap closed (%)')
 ticks=[.05,.1,.2,.5,1] if wide else [.05,.075,.1,.15,.2,.25]
 ax.xaxis.set_major_locator(FixedLocator(ticks));ax.xaxis.set_major_formatter(FuncFormatter(lambda x,pos:f'{x:g}'));ax.xaxis.set_minor_formatter(NullFormatter())
 ax.grid(alpha=.2)
 if wide:ax.axhline(100,color='.5',lw=.8,ls=':')
 return handles
for wide,name in [(True,'cropped_log_with_dpo'),(False,'tight_crop_log')]:
 f,ax=plt.subplots(figsize=(7.5,4.8),layout='constrained');handles=plot(ax,wide)
 ax.set_title('Cropped comparison including DPO' if wide else 'Original crop on a logarithmic axis')
 f.legend(handles=handles,loc='outside lower center',ncol=3,fontsize=8,handlelength=1.3,columnspacing=1)
 for ext in ['pdf','png']:f.savefig(P/f'{name}.{ext}',dpi=220,bbox_inches='tight')
 plt.close(f)
(P/'README.txt').write_text('Log-axis views of the same shared-LR (.0003), four-seed historical benchmark.\nExpanded crop: x=.05-1.2, y=0-125. Tight crop: x=.05-.25, y=0-100.\nAll methods and both DPO durations are included in the plotting data.\nTwo DPO points lie outside the expanded crop: 4000-step beta=1 at error 8.4435,\nand 8000-step beta=1 at error 178.8723. The previous full-range figure retains them.\nOther methods also have points outside the crop; this is not a full-range plot.\nLines connect nondominated four-seed means; faint markers retain dominated means.\nDPO uses 4000/8000 updates; other trained methods use 400; routing is untrained.\nThis is not an equal-compute comparison. Python source and input JSON are supplied.\n')
