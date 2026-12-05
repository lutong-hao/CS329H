"""Three-seed VM frontier at fixed training budgets. Run with scripts/python.sh."""
import csv
import json
from pathlib import Path
from statistics import mean, stdev
from collections import defaultdict
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

root = Path(__file__).resolve().parents[1] / 'results/cloud_64d_download'
out = root / 'pareto'
out.mkdir(exist_ok=True)
groups = defaultdict(dict)
for seed in range(3):
    obj = json.loads((root / f'seed{seed}/summary.json').read_text())
    assert obj['status'] == 'complete' and obj['seed'] == seed and not obj['smoke']
    for r in obj['results']:
        if r['step'] not in (400, 1200):
            continue
        k = (r['step'], r['family'], r.get('teacher_samples'), r.get('lambda'), r.get('beta_dpo'), r.get('lr'))
        assert seed not in groups[k]
        groups[k][seed] = r['metrics']

points = []
for (step, method, n, lam, beta, lr), seeds in groups.items():
    assert set(seeds) == {0, 1, 2}
    xs = [r['normalized_preservation_error'] for r in seeds.values()]
    ys = [100*r['teacher_gap_closed'] for r in seeds.values()]
    points.append(dict(updates=step, method=method, teacher_per_prompt=n, penalty=lam, beta=beta, lr=lr,
                       seeds=3, style=mean(xs), reward_pct=mean(ys), style_sd=stdev(xs), reward_pct_sd=stdev(ys)))
assert len(points) == 36
colors = dict(preference='#087d78', euclidean='#b5681e', dpo='#7752a1')
markers = dict(preference='o', euclidean='s', dpo='^')
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'axes.spines.top':False,'axes.spines.right':False})
fig,axes=plt.subplots(1,2,figsize=(12,5.5),sharex=True)
fig.subplots_adjust(left=.078,right=.985,top=.73,bottom=.25,wspace=.20)
for step,ax in zip((400,1200),axes):
    pts=[p for p in points if p['updates']==step]
    for p in pts:
        p['frontier']=not any(q['style']<=p['style'] and q['reward_pct']>=p['reward_pct'] and
                              (q['style']<p['style'] or q['reward_pct']>p['reward_pct']) for q in pts)
    front=sorted((p for p in pts if p['frontier']),key=lambda p:p['style'])
    ax.plot([p['style'] for p in front],[p['reward_pct'] for p in front],ls='--',lw=1.4,color='#293944',zorder=2)
    for p in sorted(pts,key=lambda p:p['teacher_per_prompt']==16):
        color=colors[p['method']]
        # Small open markers remain distinguishable at nearly coincident budgets.
        open_=p['teacher_per_prompt']==16
        ax.scatter(p['style'],p['reward_pct'],s=30 if open_ else 90,marker=markers[p['method']],
                   facecolor='white' if open_ else color,edgecolor=color,lw=1.35,zorder=4 if open_ else 3)
    for p in front:
        if p['teacher_per_prompt']!=256: continue
        if p['method']=='preference' and p['penalty']==1 and step==400: off=(-30,2)
        elif p['method']=='preference': off=(-43,3)
        elif p['penalty']==.1: off=(-34,8)
        else: off=(4,9)
        ax.annotate(f"λ={p['penalty']:g}",(p['style'],p['reward_pct']),xytext=off,textcoords='offset points',color=colors[p['method']],fontsize=9)
    ax.set(xscale='log',xlim=(.0013,.58),ylim=(-1,21) if step==400 else (-3,70),
           xlabel='Normalized style error  (lower is better)')
    ax.set_xticks([.002,.005,.01,.03,.1,.3], ['.002','.005','.01','.03','.1','.3'])
    ax.set_title(f'{step:,} updates',loc='left',fontweight='bold')
    ax.set_ylabel('Teacher reward gap recovered (%)')
    ax.grid(alpha=.16)
handles=[Line2D([],[],ls='',marker=markers[k],color=col,label=name) for (k,col),name in zip(colors.items(),['Preference OT','Euclidean OT','Diffusion-DPO'])]
handles.append(Line2D([],[],ls='--',color='#293944',label='Empirical frontier'))
fig.legend(handles=handles,loc='upper left',bbox_to_anchor=(.068,.92),ncol=4,frameon=False)
fig.suptitle('Reward vs. style preservation on the 64D experiment',x=.075,ha='left',y=.99,fontweight='bold',fontsize=17)
fig.text(.078,.084,'Each point averages three seeds at one fixed setting. Filled OT markers: 256 teacher samples/prompt; small open: 16.\nSix DPO settings per panel. Dashed lines connect nondominated means. Horizontal axis is logarithmic; vertical ranges differ.',fontsize=10,color='#455864')
for ext in ['png','pdf']:
    fig.savefig(out/f'vm_reward_style.{ext}',dpi=170)
with (out/'vm_reward_style.csv').open('w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=list(points[0]))
    w.writeheader()
    w.writerows(sorted(points,key=lambda p:(p['updates'],p['style'])))
