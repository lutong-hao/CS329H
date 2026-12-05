"""Empirical reward/preservation Pareto fronts from matched local experiments."""
from pathlib import Path
import argparse
import csv, statistics as st
from collections import defaultdict
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
ROOT=Path(__file__).resolve().parents[1]; OUT=ROOT/'results/pareto'
OUT.mkdir(exist_ok=True)
def read(p):
 with (ROOT/p).open() as f:return list(csv.DictReader(f))
parser=argparse.ArgumentParser()
parser.add_argument('--include-high-lambda',action='store_true')
parser.add_argument('--include-euclidean-sweep',action='store_true')
parser.add_argument('--include-extreme-lambda',action='store_true')
args=parser.parse_args()
if args.include_extreme_lambda:args.include_euclidean_sweep=True
fixed_name='reward_style_400_high_lambda' if args.include_high_lambda else 'reward_style_400'
if args.include_euclidean_sweep:
 args.include_high_lambda=True
 fixed_name='reward_style_400_expanded_euclidean'
if args.include_extreme_lambda:fixed_name='reward_style_400_extreme_lambda'
raw=[]
for r in read('results/efficiency/metrics.csv'):
 if int(r['teacher_samples'])!=256:continue
 raw.append(dict(r,condition=f"{r['family']}_lambda{r['lambda']}",candidate=f"λ={float(r['lambda']):g}",source='efficiency'))
if args.include_high_lambda:
 for r in read('results/efficiency_high_lambda/metrics.csv'):
  if float(r['lambda'])<=10:continue  # lambda=10 is a replication check, not a new candidate.
  raw.append(dict(r,condition=f"{r['family']}_lambda{r['lambda']}",candidate=f"λ={float(r['lambda']):g}",source='efficiency_high_lambda'))
if args.include_euclidean_sweep:
 for r in read('results/efficiency_euclidean_sweep/metrics.csv'):
  if float(r['lambda'])==10:continue  # Replication control is already present.
  raw.append(dict(r,condition=f"{r['family']}_lambda{r['lambda']}",candidate=f"λ={float(r['lambda']):g}",source='efficiency_euclidean_sweep'))
if args.include_extreme_lambda:
 for r in read('results/efficiency_extreme_lambda/metrics.csv'):
  if float(r['lambda'])==10:continue
  raw.append(dict(r,condition=f"{r['family']}_lambda{r['lambda']}",candidate=f"λ={float(r['lambda']):g}",source='efficiency_extreme_lambda'))
for r in read('results/dpo_large/metrics.csv'):
 raw.append(dict(r,family='dpo',condition=r['candidate'],source='dpo_large'))
groups=defaultdict(list)
for r in raw:groups[(r['family'],r['condition'],int(r['step']))].append(r)
points=[]
for (family,condition,step),rows in groups.items():
 assert len(rows)==3 and sorted(int(r['seed']) for r in rows)==[0,1,2]
 x=[float(r['normalized_preservation_error']) for r in rows]
 y=[100*float(r['teacher_gap_closed']) for r in rows]
 points.append(dict(family=family,condition=condition,step=step,n=3,style_error=st.mean(x),style_error_sd=st.stdev(x),reward_gap_percent=st.mean(y),reward_gap_percent_sd=st.stdev(y),content_error=st.mean(float(r['normalized_teacher_error']) for r in rows)))
refs=[dict(family='reference',condition='Original student',step=0,n=3,style_error=0.,style_error_sd=0.,reward_gap_percent=0.,reward_gap_percent_sd=0.,content_error=1.),dict(family='reference',condition='Teacher',step=0,n=3,style_error=1.,style_error_sd=0.,reward_gap_percent=100.,reward_gap_percent_sd=0.,content_error=0.)]
def frontier(ps):
 return sorted([p for p in ps if not any(q['style_error']<=p['style_error'] and q['reward_gap_percent']>=p['reward_gap_percent'] and (q['style_error']<p['style_error'] or q['reward_gap_percent']>p['reward_gap_percent']) for q in ps)],key=lambda p:p['style_error'])
styles={'preference':('#087f83','o','Preference OT + penalty'),'euclidean':('#bd7928','s','Euclidean OT + penalty'),'dpo':('#8259b0','^','Diffusion-DPO')}
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'axes.spines.top':False,'axes.spines.right':False,'axes.labelcolor':'#233746','text.color':'#233746','axes.edgecolor':'#aebfc5','grid.color':'#e4eaee','savefig.facecolor':'white'})
def draw(ps,name,title,subtitle,ylim):
 front=frontier(ps)
 for p in ps:p['pareto_frontier']=any(p is q for q in front)
 with (OUT/f'{name}.csv').open('w',newline='') as f:
  writer=csv.DictWriter(f,fieldnames=list(ps[0]));writer.writeheader();writer.writerows(ps)
 fig,axs=plt.subplots(1,2,figsize=(14.2,7.0),gridspec_kw={'width_ratios':[1.1,1]})
 fig.subplots_adjust(top=.76,bottom=.29,left=.075,right=.98,wspace=.24)
 for i,ax in enumerate(axs):
  ax.set_xscale('symlog',linthresh=.000001 if args.include_extreme_lambda else .0001,linscale=.5)
  for fam,(color,marker,label) in styles.items():
   rr=[p for p in ps if p['family']==fam]
   ax.scatter([p['style_error'] for p in rr],[p['reward_gap_percent'] for p in rr],s=62 if name==fixed_name else 32,c=color,marker=marker,alpha=.88 if name==fixed_name else .55,label=label,zorder=4)
  for p in refs:
   ax.scatter(p['style_error'],p['reward_gap_percent'],s=70,c='#596976',marker='D',zorder=5)
  ax.plot([p['style_error'] for p in front],[p['reward_gap_percent'] for p in front],color='#253b47',lw=1.35,ls='--',label='Empirical Pareto frontier',zorder=3)
  ax.scatter([p['style_error'] for p in front],[p['reward_gap_percent'] for p in front],s=115,facecolors='none',edgecolors='#253b47',lw=1,zorder=6)
  ax.axhline(100,color='#84949e',lw=1,ls=':',zorder=1)
  ax.axvline(.01,color='#c7d0d6',lw=1,ls=':',zorder=1)
  ax.grid(alpha=.75);ax.set_axisbelow(True)
  ax.set_xlabel('Style preservation error ↓  (lower = better)')
  ax.set_xlim(-.000015,1.35 if i==0 else (.0055 if name==fixed_name else .012))
  ax.set_ylim((-12,ylim) if i==0 else ((-2,60) if name==fixed_name else (-4,112)))
  ticks=[0,.0001,.001,.01,.1,1] if i==0 else ([0,.0001,.001,.005] if name==fixed_name else [0,.0001,.001,.01])
  if args.include_extreme_lambda:
   ax.set_xlim(left=-.00000015)
   ticks=[0,.00001,.001,.1,1] if i==0 else [0,.00001,.0001,.001,.005]
   if i==1:
    ax.set_xscale('linear');ax.set_xlim(-.000005,.00032);ax.set_ylim(-4,33)
    ticks=[0,.0001,.0002,.0003]
  ax.set_xticks(ticks);ax.set_xticklabels(['0' if x==0 else f'{x:g}' for x in ticks])
  ax.set_title('All tested reward outcomes' if i==0 else 'Zoom: high-preservation tradeoffs',fontsize=12,loc='left',pad=12)
  if i==0:
   ax.set_ylabel('True reward gain (% of original → teacher gap) ↑')
   ax.annotate('Teacher',xy=(1,100),xytext=(-8,12),textcoords='offset points',ha='right',fontsize=10,color='#596976')
  if not (args.include_extreme_lambda and i==1):
   ax.annotate('Original',xy=(0,0),xytext=(8,-16) if i==0 else (8,7),textcoords='offset points',fontsize=9,color='#596976')
  if i==0 or name!=fixed_name:ax.text(.02,100, 'Teacher reward = 100% ',transform=ax.get_yaxis_transform(),ha='left',va='bottom',fontsize=9,color='#6b7e88')
 if name==fixed_name:
  for p in ps:
   if p['family'] in ['preference','euclidean'] and p['style_error']<.01:
    if args.include_extreme_lambda and float(p['condition'].split('lambda')[1])<1000:continue
    label='λ='+p['condition'].split('lambda')[1].rstrip('0').rstrip('.')
    if args.include_extreme_lambda:
     positions={'preference_lambda10000.0':(.000004,5.5),'preference_lambda3000.0':(.000025,9),'preference_lambda1000.0':(.000065,14),'euclidean_lambda10000.0':(.000001,-2.5),'euclidean_lambda3000.0':(.000047,-2.5),'euclidean_lambda1000.0':(.000088,1.3)}
     axs[1].annotate(label,(p['style_error'],p['reward_gap_percent']),xytext=positions[p['condition']],textcoords='data',fontsize=8.5,color=styles[p['family']][0],arrowprops=dict(arrowstyle='-',color=styles[p['family']][0],lw=.65))
     continue
    off={'preference_lambda0.1':(-10,-17),'preference_lambda1.0':(4,8),'preference_lambda10.0':(-35,9),'euclidean_lambda1.0':(7,5),'euclidean_lambda10.0':(8,-17),'preference_lambda30.0':(6,6),'preference_lambda100.0':(-40,8),'preference_lambda300.0':(-40,8)}.get(p['condition'],(5,-15) if p['family']=='euclidean' else (5,6))
    axs[1].annotate(label,(p['style_error'],p['reward_gap_percent']),xytext=off,textcoords='offset points',fontsize=8.5,color=styles[p['family']][0])
 handles,labels=axs[0].get_legend_handles_labels()
 fig.legend(handles,labels,loc='upper left',bbox_to_anchor=(.07,.88),ncol=4,frameon=False,fontsize=10)
 fig.suptitle(title,x=.075,y=.99,ha='left',fontsize=20,fontweight='bold')
 fig.text(.075,.925,subtitle,fontsize=11,color='#536974')
 fig.text(.075,.045,'Each point is one fixed hyperparameter/checkpoint setting, averaged across 3 matched seeds; all grid settings included.\nFrontier minimizes style error and maximizes mean true reward. Dashed segments connect observed points, not tested interpolations.\nReward above 100% can exploit the unbounded synthetic utility; it does not mean better teacher imitation.',fontsize=10,linespacing=1.55,color='#536974')
 for ext in ['png','pdf']:fig.savefig(OUT/f'{name}.{ext}',dpi=190,bbox_inches='tight')
 plt.close(fig)
 print(name,'points',len(ps),'frontier',[(p['condition'],p['step'],round(p['style_error'],6),round(p['reward_gap_percent'],2)) for p in front])
fixed=[dict(p) for p in points if p['step']==400]+[dict(p) for p in refs]
draw(fixed,fixed_name,'Reward vs. style preservation — including Diffusion-DPO','Matched 200,000-comparison local study · 400 updates per candidate · OT: 256 teacher samples / prompt',max(115, max(p['reward_gap_percent'] for p in fixed)*1.1))
if not args.include_high_lambda:draw([dict(p) for p in points]+[dict(p) for p in refs],'reward_style_all_checkpoints','Reward–preservation frontier across all saved checkpoints','Exploratory unequal-budget envelope · OT: 100–1,200 updates; DPO: 100–12,000 · 200k comparisons',1160)
(OUT/'README.txt').write_text('''Local reward/style Pareto plots

Main plot: reward_style_400.png / .pdf. All 12 configurations at exactly
400 updates: 3 penalties per OT family and 6 beta/learning-rate DPO settings.
Supplement: reward_style_all_checkpoints.png / .pdf. All 72 configuration/checkpoint
means (30 OT + 42 DPO), plus original/teacher references. Unequal update budgets.

Data: results/efficiency/metrics.csv (teacher_samples=256) and
results/dpo_large/metrics.csv. Three paired seeds per point. Reward training and
DPO use the same 200,000 observed comparison pairs. DPO itself uses no teacher
outputs. OT also consumes teacher samples and reward fitting. Equal updates are
not equal compute. No VM results are included.

x = normalized squared sliced-Wasserstein mismatch to original-student outputs
in the true preference-irrelevant subspace. Lower means better preservation.
This includes synthetic style and other irrelevant coordinates. Common-noise
coupling may reduce empirical distances; independent-reference metrics are saved
in the source CSVs. Original=0; teacher=1. The x axis is symlog to show zero.
y = 100*(mean true utility adapted - original)/(teacher - original), computed
within each seed before averaging. Original=0%; teacher=100%; values are uncapped.

A point is nondominated if no other tested point has both at most its mean style
error and at least its mean reward, with one strict improvement. Frontier is a
post-hoc description of test-grid means, NOT validation-based model selection,
a confidence region, or proof of population dominance. CSVs include sample SDs.
Connecting segments do not establish achievable intermediate outcomes.

Native and goal-aware DPO selection are policies that choose among these same
DPO checkpoints; they are not extra models and are not duplicated here. Earlier
20k-pair, oracle, and no-penalty ablations are not pooled into this matched-data
frontier. The plots include all three trained method families in the 200k study.
A high reward can come with worse teacher-content fidelity because true utility
is linear and unbounded off the catalog. Content error is retained in the CSVs.

Rebuild: bash scripts/python.sh scripts/plot_local_pareto.py
''')

if args.include_high_lambda:
 (OUT/'README.txt').write_text((OUT/'README.txt').read_text()+'\nExtension: reward_style_400_high_lambda adds preference OT lambda=30,100,300 at 400 updates. Source: results/efficiency_high_lambda/metrics.csv. Lambda=10 was rerun as a consistency check and is not duplicated. All baseline settings remain in the plot. This is an exploratory follow-up sweep.\n')

if args.include_euclidean_sweep:
 (OUT/'README.txt').write_text((OUT/'README.txt').read_text()+'\nExpanded comparison: reward_style_400_expanded_euclidean adds Euclidean OT lambda=0.3,3,5,7,30,100,300. Source: results/efficiency_euclidean_sweep/metrics.csv. Lambda=10 replication is excluded from the plot to avoid duplicates. Includes the larger preference penalties and every original DPO setting. Rebuild with --include-euclidean-sweep.\n')

if args.include_extreme_lambda:
 (OUT/'README.txt').write_text((OUT/'README.txt').read_text()+'\nExtreme penalties: reward_style_400_extreme_lambda adds lambda=1000,3000,10000 for both OT methods, all at 400 updates with the original optimizer settings. Source: results/efficiency_extreme_lambda/metrics.csv. Six lambda=10 controls are checked and not duplicated in the figure. Only the six new candidates are labeled; all candidates are shown in the left panel. Left x-axis uses symlog with linear threshold 1e-6; right panel uses a linear zoom. Rebuild with --include-extreme-lambda.\n')
