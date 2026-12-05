"""Compact paper figures and supporting plots from cached-data revision checks."""
from pathlib import Path
import json
import csv
import hashlib
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from PIL import Image

OUT=Path(__file__).resolve().parent
read=lambda name:json.loads((OUT/'evidence'/name).read_text())
d=read('revision_controls.json');old=read('interpretability_analysis.json');syn=read('synthetic_seed_analysis.json')
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.spines.top':False,
    'axes.spines.right':False,'pdf.fonttype':42,'axes.titleweight':'bold'})
colors={'gradient':'#16718b','pca':'#ae5a28','prompt_only':'#8a549d','random':'#777777'}
def save(fig,name):
    for ext in ['pdf','png']:fig.savefig(OUT/'plots'/f'{name}.{ext}',dpi=240)
    plt.close(fig)

fig,axs=plt.subplots(1,2,figsize=(7.2,2.65),gridspec_kw={'width_ratios':[1.12,1]})
fig.subplots_adjust(left=.08,right=.98,bottom=.26,top=.86,wspace=.42)
ax=axs[0];ranks=np.arange(1,257)
for name,label in [('gradient','Gradient'),('pca','PCA'),('prompt_only','Prompt only')]:
    ax.plot(ranks,np.array(d['bases'][name]['coverage_curve'])*100,color=colors[name],lw=1.7,label=label)
for key,col in [('held_h',colors['gradient']),('held_pca',colors['pca'])]:
    ci=np.array(old[key]['ci95'])*100;ax.fill_between(ranks,ci[:,0],ci[:,1],color=col,alpha=.15,lw=0)
ax.plot(ranks,np.array(old['fit_cumulative'])*100,color=colors['gradient'],ls=':',lw=1,label='Gradient (fit)')
ax.plot(ranks,ranks/1280*100,color=colors['random'],ls='--',lw=1,label='Random expectation')
ax.set(xlim=(1,256),ylim=(0,100),xticks=[1,64,128,256],xticklabels=['1','64\n(5%)','128\n(10%)','256\n(20%)'],
    xlabel='Rank k (fraction of pooled dimensions)',ylabel='Gradient energy retained (%)')
ax.legend(loc='center right',bbox_to_anchor=(1,.49),fontsize=6.6,frameon=True,framealpha=.9,labelspacing=.2)
ax.set_title('(a) Compact local reward sensitivity',loc='left',fontsize=9)
ax.grid(alpha=.12)
ax=axs[1];names=['gradient','pca','prompt_only','random'];labels=['Gradient','PCA','Prompt only','Random mean']
full=d['full']['human_accuracy']['estimate']*100
ax.axvline(full,color='#263747',lw=1.2,ls='--',label='Full score (76.8%)')
for k,off,mark,col in [('64',.13,'o','#16718b'),('128',-.13,'s','#ae5a28')]:
    values=[d['bases'][n][k]['margin']['human_accuracy'] if n!='random' else d['random'][k]['margin']['human_accuracy'] for n in names]
    point=np.array([v['estimate'] for v in values])*100;ci=np.array([v['ci95'] for v in values])*100
    ax.errorbar(point,np.arange(4)[::-1]+off,xerr=[point-ci[:,0],ci[:,1]-point],fmt=mark,color=col,ms=4,capsize=2,label='Rank '+k)
ax.set(yticks=np.arange(4)[::-1],yticklabels=labels,ylim=(-.5,3.5),xlim=(60,81),xticks=[60,65,70,75,80],xlabel='Human-choice agreement (%)')
ax.tick_params(axis='y',length=0,labelsize=8);ax.grid(axis='x',alpha=.12)
ax.set_title('(b) Prediction gains do not follow',loc='left',fontsize=9)
ax.legend(loc='upper center',bbox_to_anchor=(.43,-.27),fontsize=7,frameon=False,ncol=3,columnspacing=.8,handlelength=1.4)
save(fig,'geometry_revision')

fig,axs=plt.subplots(1,2,figsize=(7.2,2.45),gridspec_kw={'width_ratios':[1.3,1]})
fig.subplots_adjust(left=.08,right=.98,bottom=.25,top=.86,wspace=.35)
ax=axs[0]
for method,label,col in [('preference','Preference OT','#16718b'),('projected_isotropic','Isotropic OT','#31946d')]:
    points=np.array([[r['error'],r['gap_percent']] for r in syn['baseline_means'] if r['method']==method])
    ax.scatter(points[:,0],points[:,1],color=col,s=9,alpha=.4)
    frontier=[];best=-np.inf
    for p in sorted(points,key=lambda p:(p[0],-p[1])):
        if p[1]>best:frontier.append(p);best=p[1]
    f=np.array(frontier);ax.plot(f[:,0],f[:,1],color=col,lw=1.5,label=label)
baseline=next(r for r in syn['conditions'] if r['world']=='styles3_rank8' and r['condition']=='learned')
means=np.mean(baseline['per_seed_percent'],axis=0)
ax.scatter([.1,.1],means,facecolors='white',edgecolors=['#16718b','#31946d'],s=27,zorder=4)
ax.axvline(.1,color='#777777',ls=':',lw=.8)
ax.annotate('72.9% / 64.4%',(.1,means.mean()),xytext=(.15,42),textcoords='data',fontsize=8,
            arrowprops={'arrowstyle':'-','color':'#555555'})
ax.scatter([0,1],[0,100],color='#263747',s=14,zorder=5)
ax.annotate('Original',(0,0),xytext=(4,7),textcoords='offset points',fontsize=7)
ax.annotate('Teacher',(1,100),xytext=(-3,6),textcoords='offset points',ha='right',fontsize=7)
ax.set(xscale='symlog',xlim=(-.001,1.12),ylim=(-5,115),xlabel='Normalized preservation error',ylabel='Utility gap closed (%)')
ax.set_xscale('symlog',linthresh=.01)
ax.set_xticks([0,.01,.1,1]);ax.set_xticklabels(['0','.01','.10','1'])
ax.set_title('(a) Matched-preservation comparison',loc='left',fontsize=9)
ax.legend(loc='lower right',fontsize=7,frameon=False);ax.grid(alpha=.12)
ax=axs[1];gain=np.array(baseline['paired_gain_pp']);y=np.arange(4)[::-1]
ax.axvline(0,color='#888888',ls=':',lw=.8);ax.axvline(gain.mean(),color='#16718b',lw=1,ls='--')
ax.scatter(gain,y,color='#16718b',s=25)
for xx,yy in zip(gain,y):ax.text(xx+.35,yy,f'{xx:+.1f}',va='center',fontsize=8)
ax.set(yticks=y,yticklabels=['Seed 0','Seed 1','Seed 2','Seed 3'],xlim=(0,15),ylim=(-.5,3.5),
       xlabel='Paired gain at $E_\perp=0.10$ (pp)')
ax.set_title('(b) Four positive paired gains',loc='left',fontsize=9)
ax.text(.03,.96,'Dashed: mean +8.5 pp',transform=ax.transAxes,fontsize=7.5,va='top')
ax.grid(axis='x',alpha=.12);ax.tick_params(axis='y',length=0)
save(fig,'synthetic_revision')

fig=plt.figure(figsize=(7.2,3.1),facecolor='white')
fig.text(.02,.98,'(a) Concept enrichment over PCA',weight='bold',fontsize=9,va='top')
fig.text(.56,.98,'(b) PickScore image projections',weight='bold',fontsize=9,va='top')
ax=fig.add_axes([.17,.25,.33,.58]);concepts=d['concepts']
selected=['photorealism','color_saturation','legible_text','depth_perspective'];ix=[concepts.index(c) for c in selected]
e=d['semantic_enrichment']['64'];point=np.array(e['estimate'])[ix]*100;y=np.arange(4)[::-1]
lo=np.array(e['family_min'])[ix]*100;hi=np.array(e['family_max'])[ix]*100
ax.axvline(0,color='#777777',lw=.8)
for yy,l,h,p in zip(y,lo,hi,point):
    ax.plot([l,h],[yy,yy],color='#9aa6ad',lw=2);ax.plot(p,yy,'o',color='#16718b' if p>=0 else '#ae5a28',ms=5)
ax.set(yticks=y,yticklabels=['Photorealism','Saturation','Legible text','Depth / perspective'],ylim=(-.5,3.5),
    xlabel='Gradient minus PCA alignment (pp)')
ax.tick_params(axis='y',length=0,labelsize=8);ax.grid(axis='x',alpha=.12)
ax.text(-.36,-.33,'Dot: 24-pair mean probe; line: range across\nthree wording families (not a confidence interval).',transform=ax.transAxes,fontsize=7.1)
provenance=[]
for row,record in enumerate(d['pickscore_examples']):
    top=.89-row*.44;concept=record['concept'];order=record['lower_to_higher_order']
    title='Color saturation' if concept=='color_saturation' else 'Photorealism'
    fig.text(.56,top,title+'  (lower → higher)',fontsize=8.5,weight='bold',va='top')
    info=dict(record,encoder='PickScore',selection='Preserved archived SigLIP-selected examples, then rescored with PickScore; no new selection based on PickScore.')
    info['verified_images']=[]
    for col,side in enumerate(order):
        # Existing files are in original lower-to-higher order, verified below.
        src=OUT.parents[1]/'output/preference/semantic-expanded/run/full'/record['image_paths'][side]
        dst=OUT/'examples'/f'{concept}-{col}.jpg'
        assert hashlib.sha256(src.read_bytes()).digest()==hashlib.sha256(dst.read_bytes()).digest()
        box=fig.add_axes([.56+col*.22,top-.34,.20,.29]);box.imshow(Image.open(dst));box.set_axis_off()
        box.text(.5,-.04,f"$s_a={record['scores_original_order'][side]:+.3f}$",ha='center',va='top',transform=box.transAxes,fontsize=8)
        info['verified_images'].append(dict(file=str(dst.relative_to(OUT)),sha256=hashlib.sha256(dst.read_bytes()).hexdigest()))
    provenance.append(info)
(OUT/'evidence/pickscore_image_provenance.json').write_text(json.dumps(provenance,indent=2)+'\n')
save(fig,'semantic_revision')

with PdfPages(OUT/'supporting_analysis.pdf') as pdf:
    # All conditions, including failures, with all four seed differences.
    fig,ax=plt.subplots(figsize=(8.3,7.5));fig.subplots_adjust(left=.30,right=.96,top=.89,bottom=.23)
    labels=[]
    for i,r in enumerate(syn['conditions']):
        if r['condition']=='learned':label=r['world'].replace('styles','').replace('_rank',' styles / rank ')
        else:label='Exact reward' if r['condition']=='oracle_noise0' else 'Corruption '+r['condition'].replace('oracle_noise','')
        labels.append(label+f"  [{r['qualified_count']}/4 pass]")
        y0=len(syn['conditions'])-1-i
        ax.scatter(r['paired_gain_pp'],y0+np.linspace(-.14,.14,4),color='#16718b' if r['qualified_count']==4 else '#9b6c50',s=24,alpha=.85)
        ax.plot(r['mean_gain_pp'],y0,'|',ms=18,color='#172d40')
    ax.axvline(0,color='#555555',ls='--',lw=1)
    ax.set(yticks=range(12),yticklabels=labels[::-1],xlabel='Paired preference-OT minus isotropic-OT gain (percentage points)')
    fig.suptitle('Synthetic robustness: all paired seeds at preservation error 0.10',y=.96,fontsize=12,weight='bold')
    ax.grid(axis='x',alpha=.15)
    fig.text(.06,.06,'Dots: four paired seeds; vertical marks: means. Brackets show existing validation fidelity-gate passes.\nAll seeds remain in the main results. The baseline has no passing seeds. These are descriptive\ninterpolated test-curve comparisons, with no extrapolation or claim of a trained interpolated model.',fontsize=9)
    pdf.savefig(fig);plt.close(fig)
    # Repeated fits: within-fit-set-size sampling variation.
    fig,axs=plt.subplots(1,2,figsize=(8.3,5.5));fig.subplots_adjust(left=.09,right=.97,bottom=.23,top=.83,wspace=.30)
    for k,col in [('64','#16718b'),('128','#ae5a28')]:
        for colidx,field in enumerate(['held_coverage','mean_squared_principal_cosine']):
            for n in [128,256,512]:
                rr=[s['ranks'][k][field] for s in d['stability'] if s['fit_prompts_per_basis']==n]
                vals=np.array(rr).reshape(-1)*100
                axs[colidx].plot([n]*len(vals),vals,'.',color=col,alpha=.3,ms=5)
            means=[np.mean([s['ranks'][k][field] for s in d['stability'] if s['fit_prompts_per_basis']==n])*100 for n in [128,256,512]]
            axs[colidx].plot([128,256,512],means,'o-',color=col,label='Rank '+k)
        axs[1].axhline(int(k)/1280*100,color=col,ls=':',lw=1)
    for ax in axs:ax.set(xlabel='Fitting prompts per basis',xticks=[128,256,512]);ax.grid(alpha=.15);ax.legend(frameon=False)
    axs[0].set(ylabel='Held gradient energy retained (%)',title='Coverage improves with more fitting prompts')
    axs[1].set(ylabel='Mean squared principal cosine (%)',title='Basis overlap improves, but is incomplete')
    fig.text(.07,.08,'Ten repeated pairs of disjoint fit subsets at each size; two observed images per prompt.\nAll evaluations use the same 442 disjoint prompts. Dots show repeated-fit variation, not confidence\nintervals. Dotted horizontal lines are independent isotropic-subspace overlap expectations.',fontsize=9)
    pdf.savefig(fig);plt.close(fig)
    # Full 40-concept enrichment, no selection of only favorable concepts.
    fig,ax=plt.subplots(figsize=(8.3,11.7));fig.subplots_adjust(left=.32,right=.96,bottom=.09,top=.94)
    e=d['semantic_enrichment']['64'];y=np.arange(40)[::-1]
    for i,yy in enumerate(y):
        ax.plot([e['family_min'][i]*100,e['family_max'][i]*100],[yy,yy],color='#a9b2b6',lw=1.5)
        p=e['estimate'][i]*100;ax.plot(p,yy,'o',ms=4,color='#16718b' if p>=0 else '#ae5a28')
    ax.axvline(0,color='#666666',ls='--',lw=.8)
    ax.set(yticks=y,yticklabels=[c.replace('_',' ') for c in concepts],ylim=(-1,40),xlabel='Gradient minus PCA alignment (percentage points)')
    ax.tick_params(axis='y',length=0,labelsize=8);ax.grid(axis='x',alpha=.15)
    fig.suptitle('All 40 concepts: enrichment over PCA\nRank 64 and wording-family sensitivity',y=.98,fontsize=12,weight='bold')
    fig.text(.08,.025,'Dot: normalized 24-pair mean probe. Lines: min/max over three authored wording families,\nnot confidence intervals. All probes and bases use PickScore; overlap is unsigned and noncausal.',fontsize=9)
    pdf.savefig(fig);plt.close(fig)

# Machine-readable complete comparisons, including diagnostics excluded from main text.
with (OUT/'evidence/control_metrics.csv').open('w') as f:
    writer=csv.writer(f);writer.writerow(['basis','rank','gradient_energy','feature_variance','human_accuracy','full_sign_agreement','log_loss','brier','relative_margin_mse'])
    for name,result in d['bases'].items():
        for k in ['64','128']:
            r=result[k];writer.writerow([name,k,r['reward_energy']['estimate'],r['feature_variance']['estimate'],*[r['margin'][m]['estimate'] for m in ['human_accuracy','full_sign_agreement','log_loss','brier','relative_margin_mse']]])
    for k in ['64','128']:
        r=d['random'][k];writer.writerow(['random_mean',k,r['reward_energy']['mean'],r['feature_variance']['mean'],*[r['margin'][m]['estimate'] for m in ['human_accuracy','full_sign_agreement','log_loss','brier','relative_margin_mse']]])
print('Wrote three revised main figures, three-page supporting plots, and complete control metrics.')
