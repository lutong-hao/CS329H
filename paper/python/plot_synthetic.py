"""Recreate the synthetic plot from its actual archived plotted values.

No PDF extraction, screen tracing, model inference, smoothing or synthetic data.
Run: MPLCONFIGDIR=/tmp/cs329h-mpl python3 python/plot_synthetic.py
"""
from pathlib import Path
import csv,hashlib,json
import numpy as np
from PIL import Image
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator,FuncFormatter,NullFormatter
from plot_style import plt,COLORS as C,grid,range_markers
ROOT=Path(__file__).resolve().parents[1];DATA=ROOT/'evidence';OUT=ROOT/'plots'
OUT.mkdir(exist_ok=True);POINTS=DATA/'plotted_points';POINTS.mkdir(exist_ok=True)
read=lambda name:json.loads((DATA/name).read_text())
counts={};checks=[]
def csvwrite(name,rows):
 with (POINTS/(name+'.csv')).open('w') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n");w.writeheader();w.writerows(rows)
 counts[name]=len(rows)
def save(fig,name):
 from matplotlib.text import Text
 if name=='synthetic_tradeoff':
  # Keep labels readable when the default-size canvas is inserted into the paper.
  for artist in fig.findobj(Text):artist.set_fontsize(artist.get_fontsize()*1.5)
 fig.canvas.draw();renderer=fig.canvas.get_renderer();w,h=fig.canvas.get_width_height()
 texts=list(fig.texts)
 for ax in fig.axes:
  texts.extend([ax.xaxis.label,ax.yaxis.label,ax.title,*ax.texts])
  for axis in [ax.xaxis,ax.yaxis]:
   lo,hi=sorted(axis.get_view_interval())
   texts.extend(label for loc,label in zip(axis.get_ticklocs(),axis.get_ticklabels()) if lo<=loc<=hi)
  if ax.get_legend():texts.extend(ax.get_legend().get_texts())
 for legend in fig.legends:texts.extend(legend.get_texts())
 for text in texts:
  if text.get_visible() and text.get_text().strip():
   box=text.get_window_extent(renderer)
   if not (box.x0>=-.5 and box.y0>=-.5 and box.x1<=w+.5 and box.y1<=h+.5):
    raise AssertionError((name,text.get_text(),[box.x0,box.y0,box.x1,box.y1],[w,h]))
 fig.savefig(OUT/(name+'.png'),dpi=300,facecolor='white')
 plt.close(fig)
def centered(a,ci):
 np.testing.assert_allclose(np.mean(ci,axis=1),a,rtol=0,atol=1e-10)
 checks.append(float(np.max(np.abs(np.mean(ci,axis=1)-a))))

# Fig. 1: default Matplotlib canvas; requested display omits the top DPO point.
# All original results remain in the input JSON.
fig,ax=plt.subplots(figsize=(6.4,4.8));fig.subplots_adjust(left=.16,right=.98,bottom=.16,top=.95)
rows=read('synthetic_plot_means.json');export=[];handles=[]
series=[('preference',400,'Preference OT (ours)',C['gradient'],'o'),('projected_isotropic',400,'Isotropic projected OT',C['isotropic'],'s'),('euclidean',400,'Euclidean OT: shared penalty',C['pca'],'^'),('dpo',8000,'Diffusion DPO: 8,000 updates',C['dpo'],'>')]
for method,steps,label,color,marker in series:
 rr=[r for r in rows if r['method']==method and r['step']==steps and r['lr']==.0003 and not(method=='dpo' and r['parameter'] in [1,100,10])]
 pts=np.array([[r['style_error'],r['reward_pct']] for r in rr]);front=[];best=-np.inf
 for p in sorted(pts,key=lambda p:(p[0],-p[1])):
  if p[1]>best:front.append(p);best=p[1]
 front=np.array(front)
 ax.scatter(*pts.T,color=color,marker=marker,s=14,alpha=.35)
 ax.plot(*front.T,color=color,marker=marker,ms=3,lw=1.5)
 for r in rr:
  export.append(dict(method=method,updates=steps,learning_rate=r['lr'],parameter=r['parameter'],normalized_preservation_error=r['style_error'],gap_closed_percent=r['reward_pct'],on_joined_frontier=any(np.array_equal([r['style_error'],r['reward_pct']],p) for p in front)))
 handles.append(Line2D([],[],color=color,marker=marker,label=label,lw=1.5,ms=3))
ax.set(xscale='log',xlim=(.05,1.2),ylim=(35,90),xlabel='Normalized preservation error (log scale)',ylabel='Teacher utility gap closed (%)')
ax.xaxis.set_major_locator(FixedLocator([.05,.1,.2,.5,1]));ax.xaxis.set_major_formatter(FuncFormatter(lambda x,pos:f'{x:g}'));ax.xaxis.set_minor_formatter(NullFormatter());grid(ax)
ax.legend(handles=handles,loc='upper left',ncol=1,frameon=True,facecolor='white',edgecolor='none',framealpha=.9,handlelength=1.5,fontsize=6.3)
csvwrite('synthetic_tradeoff',export);save(fig,'synthetic_tradeoff')
