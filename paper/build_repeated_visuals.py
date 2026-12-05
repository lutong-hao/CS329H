"""Clear measured rank curves and paired comparisons from repeated prompt CV."""
from pathlib import Path
import csv,json
import numpy as np
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.lines import Line2D
from plot_style import plt,COLORS as C,grid,range_markers

OUT=Path(__file__).resolve().parent
read=lambda name:json.loads((OUT/'evidence'/name).read_text())
display=read('centered_plot_statistics.json')
r=display['linear'];d=read('revision_controls.json')
old=read('interpretability_analysis.json');concept=display['concept']
assert r['status']=='completed' and r['repeats']==3
clean=display['coverage']
assert clean['status']=='completed' and clean['evaluation_prompts']==441
for name in ['gradient','pca','prompt_only']:
    d['bases'][name]['coverage_curve']=clean['bases'][name]['coverage_curve']
old['held_h']['ci95']=clean['bases']['gradient']['ci95']
old['held_pca']['ci95']=clean['bases']['pca']['ci95']
RANKS=np.array(r['ranks'])
NAMES=[('gradient','Gradient'),('pca','PCA'),('prompt_only','Prompt-derived'),('random','Random')]

def save(fig,name):
    for ext in ['pdf','png']:fig.savefig(OUT/'plots'/f'{name}.{ext}',dpi=240)
    plt.close(fig)

def curve(ax,metric,all_bands=False):
    scale=100 if metric=='accuracy' else 1
    for name,label in NAMES:
        m=[r['models'][name][str(k)][metric] for k in RANKS]
        point=np.array([v['estimate'] for v in m])*scale
        ci=np.array([v['ci95'] for v in m])*scale
        emphasized=name in ['gradient','pca']
        ax.plot(RANKS,point,color=C[name],label=label,lw=2 if emphasized else 1.2,
            ls='-' if emphasized else '--',marker='o' if emphasized else None,ms=2.5,
            zorder=4 if emphasized else 2)
        if emphasized or all_bands:
            ax.fill_between(RANKS,ci[:,0],ci[:,1],color=C[name],alpha=.10 if emphasized else .05,lw=0)
    teacher=r['models']['teacher']['1280'][metric]['estimate']*scale
    full=r['models']['uncompressed']['1280'][metric]['estimate']*scale
    ax.axhline(teacher,color=C['teacher'],ls='--',lw=.9)
    ax.axhline(full,color=C['teacher'],ls=':',lw=.9)
    if metric=='accuracy':
        ax.axhline(r['models']['fixed_side']['1280']['accuracy']['estimate']*100,
                   color='#b0b0b0',ls='-.',lw=.7)
        ax.set(ylim=(49,81),yticks=[50,60,70,80],ylabel='Accuracy (%)')
        ax.text(.98,.97,f'Teacher model: {teacher:.1f}%',ha='right',va='top',
            transform=ax.transAxes,fontsize=6.2,color=C['teacher'])
    else:
        ax.set(ylim=(.48,.72),yticks=[.50,.55,.60,.65,.70],ylabel='Log loss (lower is better)')
    ax.set_xscale('log',base=2)
    ax.set(xlim=(1,512),xticks=[1,8,64,512],xticklabels=['1','8','64','512'],xlabel='Subspace rank k')
    grid(ax)

def shared_legend(fig,y=.005):
    handles=[Line2D([],[],color=C[n],lw=2 if n in ['gradient','pca'] else 1.2,
        ls='-' if n in ['gradient','pca'] else '--',label=label) for n,label in NAMES]
    handles += [Line2D([],[],color=C['teacher'],ls='--',lw=.9,label='Teacher'),
                Line2D([],[],color=C['teacher'],ls=':',lw=.9,label='Uncompressed head')]
    fig.legend(handles=handles,loc='lower center',bbox_to_anchor=(.5,y),ncol=6,
        frameon=False,fontsize=6.4,columnspacing=1,handlelength=1.7)

fig,axs=plt.subplots(1,3,figsize=(7.2,2.75),gridspec_kw={'width_ratios':[.9,1,1]})
fig.subplots_adjust(left=.07,right=.985,bottom=.26,top=.86,wspace=.43)
ax=axs[0];k=np.arange(1,257)
for name,label in NAMES[:3]:
    ax.plot(k,np.array(d['bases'][name]['coverage_curve'])*100,color=C[name],
        lw=2 if name in ['gradient','pca'] else 1.2,ls='--' if name=='prompt_only' else '-')
for key,name in [('held_h','gradient'),('held_pca','pca')]:
    ci=np.array(old[key]['ci95'])*100;ax.fill_between(k,ci[:,0],ci[:,1],color=C[name],alpha=.1,lw=0)
ax.plot(k,k/1280*100,color=C['random'],ls='--',lw=1.2)
ax.set(xlim=(1,256),ylim=(0,100),xticks=[1,128,256],yticks=[0,25,50,75,100],
    xlabel='Subspace rank k',ylabel='Gradient energy retained (%)')
ax.set_title('(a) Reward sensitivity',loc='left',fontsize=8);grid(ax)
for ax,metric,title in zip(axs[1:],['accuracy','log_loss'],['(b) Human preferences','(c) Probability quality']):
    curve(ax,metric);ax.set_title(title,loc='left',fontsize=8)
shared_legend(fig)
save(fig,'geometry_revision')

def alignment_plot(ax):
    names=concept['concepts'];y=np.arange(len(names))[::-1]
    for name,offset,marker,label in [('gradient',.22,'o','Gradient'),('pca',0,'s','PCA'),('random',-.22,'D','Random')]:
        x=np.array(concept[name]['estimate'])*100
        bounds=np.array(concept[name]['seed_range95' if name=='random' else 'refit_range95'])*100
        range_markers(ax,y+offset,x,bounds,C[name],marker,label,horizontal=True,markersize=3.6)
    ax.set(xlim=(0,82),ylim=(-.6,len(names)-.4),yticks=y,
        yticklabels=[n.replace('_',' ').capitalize() for n in names],xlabel='Concept alignment retained (%)')
    ax.tick_params(axis='y',length=0,labelsize=7.2);grid(ax,axis='x')

with PdfPages(OUT/'supporting_analysis.pdf') as pdf:
    fig,axs=plt.subplots(1,2,figsize=(8.3,6))
    fig.subplots_adjust(left=.09,right=.97,bottom=.40,top=.85,wspace=.28)
    for ax,metric,title in zip(axs,['accuracy','log_loss'],['Human preference accuracy','Bradley-Terry log loss']):
        curve(ax,metric,all_bands=True);ax.set_title(title)
    fig.suptitle('Rank curves averaged over repeated prompt splits',y=.95,fontsize=12,weight='bold')
    shared_legend(fig,y=.28)
    fig.text(.07,.15,'Three repetitions of five-fold prompt-disjoint evaluation; three-fold inner regularization selection.\n1,471 normalized prompt groups / 6,000 pairs. Lines connect bootstrap means at 16 ranks.\nShading: mean +/- 1.96 bootstrap SD (pointwise normal approximation), conditional on fitted models.\nDash-dot: fixed-side baseline selected on training labels. Each compressed head has 2k coefficients.',fontsize=9)
    fig.text(.07,.045,'Accuracy scores decisions; log loss also scores their confidence. Metrics are averaged across fits;\npredictions are never ensembled. Repeated partitions do not create new independent observations.',fontsize=9)
    pdf.savefig(fig);plt.close(fig)

    fig,axs=plt.subplots(1,2,figsize=(8.3,6.4))
    fig.subplots_adjust(left=.10,right=.97,bottom=.42,top=.84,wspace=.30)
    for ax,metric,scale,title in zip(axs,['accuracy','log_loss'],[100,-1],
                                  ['Accuracy gain over PCA','Log-loss reduction versus PCA']):
        rr=[r['paired_gradient_minus_pca'][str(k)][metric] for k in RANKS]
        point=np.array([v['estimate'] for v in rr])*scale
        pointwise=np.sort(np.array([v['ci95'] for v in rr])*scale,axis=1)
        joint=np.sort(np.array([v['simultaneous95'] for v in rr])*scale,axis=1)
        ax.axhline(0,color=C['teacher'],lw=.9)
        ax.fill_between(RANKS,joint[:,0],joint[:,1],color=C['gradient'],alpha=.09,lw=0,label='Centered simultaneous 95% band')
        ax.fill_between(RANKS,pointwise[:,0],pointwise[:,1],color=C['gradient'],alpha=.22,lw=0,label='Mean +/- 1.96 bootstrap SD')
        ax.plot(RANKS,point,'o-',ms=3,color=C['gradient'],lw=2)
        ax.set_xscale('log',base=2)
        ax.set(xlim=(1,512),xticks=[1,8,64,512],xticklabels=['1','8','64','512'],
            xlabel='Subspace rank k',ylabel='Percentage points' if metric=='accuracy' else 'PCA log loss minus gradient log loss',title=title)
        grid(ax)
    fig.suptitle('Does the gradient basis compress better than PCA?',y=.95,fontsize=12,weight='bold')
    axs[0].legend(loc='lower left',frameon=False,fontsize=7)
    fig.text(.08,.29,'Dots: paired bootstrap means; inner bands: mean +/- 1.96 bootstrap SD (normal approximation).\nThe wider symmetric band uses centered maximum standardized bootstrap deviations over all\n32 contrasts. Both condition on fitted models. Above zero favors the gradient basis in both panels.',fontsize=9)
    low=r['low_rank_mean_difference']
    fig.text(.08,.15,'Descriptive mean over ranks 1, 2, 4, 8, 16, 32:\n'
        +f"Accuracy: {low['accuracy']['estimate']*100:+.2f} pp; symmetric 95% approximation "
        +f"[{low['accuracy']['ci95'][0]*100:+.2f}, {low['accuracy']['ci95'][1]*100:+.2f}].\n"
        +f"Log-loss reduction: {-low['log_loss']['estimate']:+.4f}; symmetric 95% approximation "
        +f"[{-low['log_loss']['ci95'][1]:+.4f}, {-low['log_loss']['ci95'][0]:+.4f}].",fontsize=9)
    fig.text(.08,.045,'All results reuse the existing validation archive. Bands do not fully capture training-population\nuncertainty or encoder-pretraining overlap. The low-rank summary is exploratory, not a new test set.',fontsize=9)
    pdf.savefig(fig);plt.close(fig)

    fig,ax=plt.subplots(figsize=(8.3,11.7));fig.subplots_adjust(left=.29,right=.96,bottom=.13,top=.92)
    alignment_plot(ax);ax.legend(loc='upper center',bbox_to_anchor=(.5,1.045),ncol=3,frameon=False)
    fig.suptitle('All 40 concepts: gradient, PCA and random alignment',y=.98,fontsize=12,weight='bold')
    fig.text(.07,.035,'Dots: means of 200 prompt-bootstrap basis refits; whiskers: mean +/- 1.96 refit SD.\nRandom: 20-seed mean +/- 1.96 seed SD. These symmetric spreads are descriptive, not calibrated\npopulation confidence intervals. Probe wording and encoder stay fixed. Alignment is unsigned\nand is not a causal effect or a reward preference.',fontsize=9)
    pdf.savefig(fig);plt.close(fig)

with (OUT/'evidence/centered_repeated_head_metrics.csv').open('w') as f:
    writer=csv.writer(f);writer.writerow(['basis','rank','metric','bootstrap_mean','normal_approx_low','normal_approx_high','repeat_1','repeat_2','repeat_3'])
    for name,results in r['models'].items():
        for k,metrics in results.items():
            for metric,m in metrics.items():writer.writerow([name,k,metric,m['estimate'],*m['ci95'],*m['repeat_estimates']])
with (OUT/'evidence/centered_gradient_minus_pca.csv').open('w') as f:
    writer=csv.writer(f);writer.writerow(['rank','metric','bootstrap_mean_gradient_minus_pca','normal_approx_low','normal_approx_high','centered_simultaneous_low','centered_simultaneous_high'])
    for k,metrics in r['paired_gradient_minus_pca'].items():
        for metric,m in metrics.items():writer.writerow([k,metric,m['estimate'],*m['ci95'],*m['simultaneous95']])
print('Wrote repeated-CV main curves, paired comparisons, three supporting pages and numerical tables.')
