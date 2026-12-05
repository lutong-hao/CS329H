"""Visualize the frozen-reward geometry diagnostic."""
import json
from pathlib import Path
from statistics import mean
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
dest=Path(__file__).resolve().parents[1]/'results/geometry_followup'
report=json.loads((dest/'prompt_count_audit.json').read_text());assert report['complete']
rows=report['rows']; fig,axs=plt.subplots(1,3,figsize=(11.8,4.2))
fig.subplots_adjust(top=.75,bottom=.24,left=.07,right=.98,wspace=.29)
for ax,col,title,scale in zip(axs,['overlap','irrelevant_energy','heldout_conditional_relative_error'],
                              ['Preference subspace overlap ↑','Irrelevant gradient energy ↓','Held-out cost matrix error ↓'],[100,100,100]):
    for design,style,color in [('original_then_fresh','o-','#16777a'),('fresh_only','s--','#965b37')]:
        data=[r for r in rows if r['design']==design]
        counts=sorted({r['prompts'] for r in data})
        ys=[scale*mean(r[col] for r in data if r['prompts']==n) for n in counts]
        ax.plot(counts,ys,style,color=color,ms=4,label='Original prompts first' if design!='fresh_only' else 'Fresh prompts only')
    ax.set_xscale('log',base=2); ax.set_xticks([64,256,1024,2048],['64','256','1,024','2,048'])
    ax.set_xlabel('Prompts for geometry');ax.set_ylabel('%');ax.set_title(title,fontsize=11)
    ax.grid(axis='y',alpha=.22);ax.spines[['top','right']].set_visible(False)
for ax,lim in zip(axs,[(85,100),(0,20),(0,65)]):
    lo,hi=ax.get_ylim()
    ax.set_ylim(min(lim[0],lo),max(lim[1],hi))
fig.suptitle('How many prompts does the geometry estimate need?',fontsize=16,x=.055,ha='left',y=.98)
fig.legend(*axs[0].get_legend_handles_labels(),loc='upper left',bbox_to_anchor=(.055,.91),ncol=2,frameon=False)
fig.text(.055,.035,'Three-seed means · frozen 64D rewards · 16 teacher + 16 student draws per prompt · fixed independent evaluation prompts.',fontsize=9)
fig.savefig(dest/'prompt_count.png',dpi=165)
