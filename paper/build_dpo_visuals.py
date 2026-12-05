"""Render completed VM DPO ablations; never fit models locally."""
from pathlib import Path
import json
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator,FuncFormatter,NullFormatter
from plot_style import plt,COLORS as C,grid
ROOT=Path(__file__).resolve().parent
DATA=ROOT/'evidence'/'dpo_ablation'
dpo=json.loads((DATA/'matched-preservation.json').read_text())
assert dpo['status']=='completed' and dpo['endpoints_verified']==608
old=json.loads((DATA/'original-ot-results.json').read_text())
assert old['status']['completed']==1824

def frontier(points):
    result=[];best=-np.inf
    for x,y in sorted(points,key=lambda p:(p[0],-p[1])):
        if y>best:result.append([x,y]);best=y
    return np.asarray(result)

fig,axes=plt.subplots(2,2,figsize=(8,7.6),sharex=True,sharey=True)
fig.subplots_adjust(left=.09,right=.98,top=.90,bottom=.32,hspace=.28,wspace=.15)
series=[('preference',400,'Preference OT',C['gradient'],'o','-'),
        ('projected_isotropic',400,'Isotropic OT',C['isotropic'],'s','-'),
        ('dpo',400,'DPO: 400 updates',C['dpo'],'<','--'),
        ('dpo',8000,'DPO: 8,000 updates',C['dpo'],'>','-')]
for ax,styles in zip(axes.flat,[3,8,16,32]):
    world=f'styles{styles}_rank8'
    for method,steps,label,color,marker,ls in series:
        if method=='dpo':
            rows=[r for r in dpo['mean_points'] if r['world']==world and r['steps']==steps]
            points=np.asarray([[r['preservation_error'],r['gap_closed_percent']] for r in rows])
        else:
            rows=[r for r in old['rows'] if r['world']==world and r['condition']=='learned' and r['spec']['method']==method]
            points=[]
            for penalty in sorted({r['spec']['lambda'] for r in rows}):
                rr=[r for r in rows if r['spec']['lambda']==penalty];assert len(rr)==4
                points.append([np.mean([r['test']['normalized_preservation_error'] for r in rr]),100*np.mean([r['test']['teacher_gap_closed'] for r in rr])])
            points=np.asarray(points)
        f=frontier(points)
        ax.scatter(*points.T,color=color,marker=marker,s=13,alpha=.25)
        ax.plot(*f.T,color=color,marker=marker,ms=3,ls=ls,lw=1.3)
    ax.axvline(.1,color=C['teacher'],lw=.8,ls=':')
    ax.axhline(100,color=C['teacher'],lw=.6,ls=':')
    ax.scatter([1],[100],color=C['teacher'],marker='D',s=18,zorder=4)
    ax.set(title=f'{styles} styles, rank 8',xscale='log',xlim=(.01,1.2),ylim=(-5,125))
    ax.xaxis.set_major_locator(FixedLocator([.01,.03,.1,.3,1]))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda x,pos:f'{x:g}'))
    ax.xaxis.set_minor_formatter(NullFormatter());grid(ax)
for ax in axes[-1]:ax.set_xlabel('Normalized preservation error (log scale)')
for ax in axes[:,0]:ax.set_ylabel('Teacher utility gap closed (%)')
fig.suptitle('DPO on the original synthetic ablations',fontsize=12,fontweight='bold',y=.98)
handles=[Line2D([],[],color=color,marker=marker,ls=ls,label=label,ms=4) for _,_,label,color,marker,ls in series]
handles.append(Line2D([],[],color=C['teacher'],marker='D',ls='none',label='Teacher model',ms=4))
fig.legend(handles=handles,ncol=3,loc='lower center',bbox_to_anchor=(.5,.225),frameon=False)
feasible=[next(r for r in dpo['best_measured_under_cap'] if r['world']==f'styles{m}_rank8' and r['steps']==400) for m in [3,8,16,32]]
tax=fig.add_axes([.27,.12,.64,.08]);tax.set_axis_off()
table=tax.table(cellText=[[f"{r['mean_percent']:.1f}" for r in feasible],[f"{r['mean_error']:.3f}" for r in feasible]],
    colLabels=['3 styles','8 styles','16 styles','32 styles'],rowLabels=['Best G at 400 (%)','Mean error at 400'],cellLoc='center',loc='center')
table.auto_set_font_size(False);table.set_fontsize(8);table.scale(1,1.15)
for (row,col),cell in table.get_celld().items():
    cell.set_linewidth(.5);cell.set_edgecolor('#bbbbbb')
    if row==0:cell.set_facecolor('#f3f3f3')
fig.text(.09,.083,'400-update summary: best measured G in each seed with E ≤ 0.10, then averaged; no extrapolation.',fontsize=8)
fig.text(.09,.060,'Points: four-seed means. Lines join nondominated settings. Dotted vertical line: table target E = 0.10.',fontsize=8)
fig.text(.09,.037,'OT: 400 updates. DPO: 400 or 8,000 updates; 19 settings each. Neither comparison matches compute.',fontsize=8)
fig.text(.09,.014,'Curves and feasible maxima are descriptive test summaries, not validation-selected policies.',fontsize=8)
for ext in ['pdf','png']:fig.savefig(ROOT/'plots'/f'dpo_ablation_support.{ext}',dpi=240)
plt.close(fig)

lookup={(r['world'],r['steps']):r['mean_percent'] for r in dpo['matched_preservation']}
def value(styles,steps):
    v=lookup[(f'styles{styles}_rank8',steps)]
    return '--' if v is None else f'{v:.1f}'
style_rows=[('3 (base)',3,'72.9','64.4','+8.5'),('8',8,'76.3','68.7','+7.6'),('16',16,'75.9','67.1','+8.8'),('32',32,'74.7','64.6','+10.1')]
reward_rows=[('Exact reward','81.3','67.4','+13.9'),(r'$\sigma=0.1$','80.9','67.4','+13.5'),(r'$\sigma=0.25$','79.3','66.7','+12.6'),(r'$\sigma=0.5$','74.5','64.0','+10.6'),(r'$\sigma=1$','43.3','43.9','-0.6')]
block=r'''\begin{table}[htbp]
    \centering
    \small
    \setlength{\tabcolsep}{3pt}
    \caption{\textbf{Synthetic ablations at $E_\perp=0.10$.}
    Four-seed mean utility-gap closure (\%); gain is ours minus isotropic OT (pp).
    OT uses 400 updates and DPO 8,000; both sweep 19 settings. Per-seed
    interpolation summarizes test curves, not validation-selected models.
    DPO's labels and reference stay fixed across reward corruption, so its
    values repeat on the right.}
    \label{tab:synthetic-ablation}
    \begin{minipage}[t]{0.49\linewidth}
    \centering
    \textbf{Style count ($r=8$)}\par\smallskip
    \begin{tabular}{@{}lrrrr@{}}
        \toprule
        Styles & Ours & Iso. & DPO & Gain \\
        \midrule
'''
for label,styles,ours,iso,gain in style_rows:
    block+=f'        {label} & {ours} & {iso} & {value(styles,8000)} & ${gain}$ '+r'\\'+'\n'
block+=r'''        \bottomrule
    \end{tabular}
    \end{minipage}\hfill
    \begin{minipage}[t]{0.49\linewidth}
    \centering
    \textbf{Reward corruption}\par\smallskip
    \begin{tabular}{@{}lrrrr@{}}
        \toprule
        Reward & Ours & Iso. & DPO & Gain \\
        \midrule
'''
for label,ours,iso,gain in reward_rows:
    block+=f'        {label} & {ours} & {iso} & {value(3,8000)} & ${gain}$ '+r'\\'+'\n'
block+=r'''        \bottomrule
    \end{tabular}
    \end{minipage}
\end{table}
'''
if any(v is None for (world,steps),v in lookup.items() if steps==8000):
    block=block.replace('baseline values repeat on the right.}',
        'baseline values repeat on the right. A dash means the target was not bracketed in every seed; no extrapolation is used.}')
(ROOT/'synthetic_ablation_table.tex').write_text(block)
p=ROOT/'synthetic_analysis.tex';s=p.read_text();start=s.index(r'\begin{table}');end=s.index(r'\end{table}',start)+len(r'\end{table}')
p.write_text(s[:start]+block.rstrip()+s[end:])
print('Rendered DPO curves and added verified DPO columns to both synthetic tables.')
