"""Summarize fully paired, recovered checkpoints at fixed update cutoffs."""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D

STYLES={'preference':('Preference OT','#136783','o'),
        'euclidean':('Euclidean OT','#b45e26','s'),
        'dpo':('Diffusion DPO','#80529c','^'),
        'sft':('Teacher SFT','#c24369','P'),
        'routing':('Random routing','#2c8063','D')}

def main(source,out):
    rows=json.loads(source.read_text())
    groups=defaultdict(dict)
    for row in rows:
        spec=row['spec']
        k=(json.dumps(spec,sort_keys=True),row['step'])
        assert row['seed'] not in groups[k]
        groups[k][row['seed']]=row
    means=[]
    for (spec,step),by_seed in sorted(groups.items()):
        if set(by_seed)!={0,1,2,3}:continue
        xs=[r['test']['normalized_preservation_error'] for r in by_seed.values()]
        ys=[100*r['test']['teacher_gap_closed'] for r in by_seed.values()]
        means.append(dict(spec=json.loads(spec),step=step,style=mean(xs),reward_pct=mean(ys),
                          style_sd=stdev(xs),reward_pct_sd=stdev(ys),
                          train_seconds=mean(r['train_seconds'] for r in by_seed.values())))
    out.mkdir(exist_ok=True,parents=True)
    (out/'paired-results.json').write_text(json.dumps(means,indent=2))
    fixed=[r for r in means if r['step']==400 or r['spec']['method']=='routing']
    for r in fixed:
        r['frontier']=not any(q['style']<=r['style'] and q['reward_pct']>=r['reward_pct']
                             and (q['style']<r['style'] or q['reward_pct']>r['reward_pct']) for q in fixed)
    fig,axes=plt.subplots(1,2,figsize=(12,5.8))
    fig.subplots_adjust(left=.07,right=.98,top=.74,bottom=.20,wspace=.25)
    fig.suptitle('Recovered overnight results · 64 dimensions',x=.07,y=.98,ha='left',fontsize=19,fontweight='bold')
    fig.text(.07,.90,'Complete 400-update grid · means over the same four seeds',fontsize=12)
    handles=[Line2D([],[],color=c,marker=m,ls='',label=l) for l,c,m in STYLES.values()]
    fig.legend(handles=handles,bbox_to_anchor=(.065,.86),loc='upper left',frameon=False,ncol=5)
    for i,ax in enumerate(axes):
        frontier=sorted([r for r in fixed if r['frontier'] and (i==0 or r['style']>0)],key=lambda r:r['style'])
        ax.plot([r['style'] for r in frontier],[r['reward_pct'] for r in frontier],ls='--',color='#455260',lw=1.2)
        for r in fixed:
            _,color,marker=STYLES[r['spec']['method']]
            if i and r['style']==0:continue
            ax.scatter(r['style'],r['reward_pct'],marker=marker,s=43,facecolor=color if r['frontier'] else 'white',edgecolor=color,linewidth=1.2,zorder=3)
        ax.set_ylabel('Teacher reward gap closed (%)')
        ax.grid(alpha=.15)
        ax.spines[['top','right']].set_visible(False)
    max_x=max(1,max(r['style'] for r in fixed))
    max_y=max(100,max(r['reward_pct'] for r in fixed))
    axes[0].set(xlim=(-.0005,max_x*1.12),ylim=(-4,max_y*1.08),xscale='symlog',xlabel='Normalized style error (linear near zero, then log)')
    axes[0].set_xscale('symlog',linthresh=.003)
    ticks=[x for x in [0,.003,.01,.1,1,10,100] if x<=max_x*1.12]
    axes[0].set_xticks(ticks,[f'{x:g}' for x in ticks])
    axes[1].set(xlim=(.001,.6),ylim=(-1,40),xscale='log',xlabel='Normalized style error (log scale, lower is better)')
    axes[1].set_xticks([.001,.003,.01,.03,.1,.3],['.001','.003','.01','.03','.1','.3'])
    axes[0].set_title('Full range',loc='left',fontweight='bold')
    axes[1].set_title('Detail at low style error',loc='left',fontweight='bold')
    fig.text(.07,.065,'Filled points lie on the observed frontier. Longer-update runs are pending. Routing has zero updates and uses the teacher at inference.',fontsize=9)
    fig.savefig(out/'recovered-frontier400.png',dpi=160)
    for method in STYLES:
        count=sum(r['spec']['method']==method for r in fixed)
        print(method,'paired settings',count)
    print('frontier',json.dumps([r for r in fixed if r['frontier']],indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('source',type=Path);p.add_argument('output',type=Path)
    a=p.parse_args();main(a.source,a.output)
