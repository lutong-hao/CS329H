"""No new model calls: preserve measured curve points and show unmodified cached images."""
from pathlib import Path
import sys,json,shutil,hashlib,csv,argparse
import numpy as np
R=Path(__file__).resolve().parents[1];DATA=R/"evidence/nonlinear"
from plot_style import plt,COLORS as C,grid
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--confidence-bands',action='store_true',help='Draw stored pointwise bootstrap mean +/- 1.96 SD bands.')
args=parser.parse_args()
z=np.load(DATA/'plotted_statistics.npz');alpha=z['alpha'];cm=z['curve_mean'];keep=[0,1,2,3];cols=[C['teacher'],C['gradient'],C['pca'],C['random']];labels=['Full space','Gradient','PCA','Random'];selected=[0,1,2];names=['cartoon_style','photorealism','visual_clutter'];titles=['Cartoon style','Photorealism','Visual clutter']
ch=z['curve_halfwidth'];assert ch.shape==cm.shape and np.isfinite(ch).all() and (ch>=0).all()
manifest=json.loads((DATA/'selected_examples.json').read_text())
for m in manifest:
 assert hashlib.sha256((R/m['file']).read_bytes()).hexdigest()==m['sha256']
def curves(ax,j):
 for method,color,label in zip(keep,cols,labels):
  if args.confidence_bands:ax.fill_between(alpha,cm[method,j]-ch[method,j],cm[method,j]+ch[method,j],color=color,alpha=.12,linewidth=0,zorder=1)
  ax.plot(alpha,cm[method,j],color=color,lw=1.5,ls='-' if method==0 else '--',label=label,zorder=3)
 ax.axhline(0,color='gray',ls=':',lw=.6);ax.axvline(0,color='gray',ls=':',lw=.6);grid(ax);ax.set_xlabel('Relative feature step');ax.set_xticks([-.2,-.1,0,.1,.2])
# Combined preview. Images occupy a separate labeled row, not positions on alpha.
fig=plt.figure(figsize=(10.8,5.8));lefts=[.065,.38,.695];ww=.275;axes=[]
for left,j,title in zip(lefts,selected,titles):
 ax=fig.add_axes([left,.47,ww,.45]);curves(ax,j);ax.set_title(title,fontweight='normal',fontsize=11);axes.append(ax)
axes[0].set_ylabel('Reward change')
fig.legend(*axes[0].get_legend_handles_labels(),loc='center',bbox_to_anchor=(.52,.365),ncol=4,frameon=False,fontsize=9)
fig.text(.52,.315,'Example images ordered by concept score',ha='center',fontsize=9)
for col,(left,n) in enumerate(zip(lefts,names)):
 records=[m for m in manifest if m['concept']==n]
 for k,m in enumerate(records):
  ax=fig.add_axes([left+k*(ww/3),.095,ww/3-.008,.18]);ax.imshow(plt.imread(R/m['file']));ax.set_xticks([]);ax.set_yticks([])
  for sp in ax.spines.values():sp.set_visible(False)
  ax.set_title(['Low','Middle','High'][k],fontweight='normal',fontsize=8,pad=4)
  ax.text(.5,-.08,f"{m['score']:+.3f}",ha='center',va='top',transform=ax.transAxes,fontsize=8)
fig.savefig(R/'plots'/('nonlinear_with_image_examples_and_bands.png' if args.confidence_bands else 'nonlinear_with_image_examples.png'),dpi=300);plt.close(fig)
# Preserve every displayed point and, when requested, the exact band boundaries.
with (DATA/('curve_points_with_ci.csv' if args.confidence_bands else 'curve_points.csv')).open('w') as f:
 w=csv.writer(f, lineterminator="\n");w.writerow(['concept','method','relative_step','mean_reward_change']+(['lower','upper'] if args.confidence_bands else []))
 for n,j in zip(names,selected):
  for m,label in zip(keep,labels):
   for h,(a,val) in enumerate(zip(alpha,cm[m,j])):w.writerow([n,label,a,val]+([val-ch[m,j,h],val+ch[m,j,h]] if args.confidence_bands else []))
print('Created updated figures from 1,212 stored curve points and nine existing images.')
