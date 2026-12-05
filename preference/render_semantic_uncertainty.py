"""Scientific figures and report section for confidence and prompt agreement."""
import html
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def render_section(out):
    folder=Path(out)/'uncertainty'
    if not (folder/'confidence-bounds.json').exists():return ''
    read=lambda n:json.loads((folder/n).read_text())
    b=read('confidence-bounds.json');d=read('direction-agreement.json');models=list(b['models'])
    short=['Continuation','Scratch','Regularized'];names=b['concepts']
    nice=lambda s:s.replace('_',' ').capitalize()
    def save(fig,name):
        fig.savefig(folder/(name+'.png'),dpi=160);fig.savefig(folder/(name+'.pdf'));plt.close(fig)
    def interval(ax,y,point,ci,color,label=None,linewidth=2):
        ci=np.asarray(ci);ax.hlines(y,ci[:,0],ci[:,1],color=color,lw=linewidth,label=label)
        ax.scatter(point,y,c=color,s=18,zorder=4)
    fig,axs=plt.subplots(1,2,figsize=(12,5.5))
    point=100*np.array(b['accuracy']['pair_weighted']['estimate']);ci=100*np.array(b['accuracy']['pair_weighted']['ci95'])
    interval(axs[0],np.arange(4),point,ci,'#168b82')
    axs[0].set_yticks(np.arange(4),['Native SigLIP']+short);axs[0].invert_yaxis()
    axs[0].set_xlim(53,72);axs[0].set_xlabel('Pairwise validation accuracy (%)');axs[0].set_title('Accuracy: resample 1,472 prompt clusters')
    for i,m in enumerate(models):
        r=b['models'][m]['r2']
        for j,color in enumerate(['#718396','#168b82','#c18b44']):
            interval(axs[1],[i+(j-1)*.2],[r['estimate'][j]],[r['ci95'][j]],color,
                ['Native only','Native + concepts','Native + random (seed 329)'][j] if i==0 else None)
    axs[1].set_yticks(np.arange(3),short);axs[1].invert_yaxis();axs[1].set_xlabel('Held-out explanatory R²');axs[1].set_title('R²: resample 442 evaluation prompts')
    axs[1].legend(fontsize=8,loc='lower left');axs[1].set_ylim(3.05,-.5)
    for ax in axs:ax.grid(axis='x',alpha=.15)
    fig.suptitle('95% prompt-cluster bootstrap confidence intervals',fontsize=15)
    fig.text(.02,.015,'2,500 resamples; fixed checkpoints, concept bank and explanatory fits. Validation was previously used for checkpoint selection.',fontsize=9)
    fig.tight_layout(rect=[0,.05,1,.93]);save(fig,'confidence-summary')

    scratch=b['models'][models[1]];r=scratch['heldout_learned_correlation']
    order=np.argsort(np.abs(r['estimate']))[::-1];y=np.arange(len(order))
    fig,ax=plt.subplots(figsize=(9,12))
    interval(ax,y,np.array(r['estimate'])[order],np.array(r['simultaneous_ci95'])[order],'#b0c8d8','Approx. simultaneous 95% band (40 concepts)',5)
    interval(ax,y,np.array(r['estimate'])[order],np.array(r['ci95'])[order],'#18687e','Pointwise 95% interval',2)
    ax.axvline(0,color='#777',lw=1);ax.set_yticks(y,np.array([nice(n) for n in names])[order],fontsize=9);ax.invert_yaxis()
    ax.set_xlabel('Learned-branch Pearson correlation on evaluation prompts')
    ax.legend(loc='lower right',fontsize=8);ax.set_title('Scratch head: correlations with uncertainty')
    fig.text(.02,.015,'Bands are conditional on the authored concept bank; they do not validate the concept labels.',fontsize=9)
    fig.tight_layout(rect=[0,.04,1,1]);save(fig,'correlation-bounds')

    sg=d['encoders']['siglip'];pk=d['encoders']['pickscore'];order=np.argsort([x['mean_pairwise_cosine'] for x in sg])[::-1]
    fig,axs=plt.subplots(1,3,figsize=(15,13),sharey=True)
    for data,color,label in [(sg,'#168b82','SigLIP'),(pk,'#9765a2','PickScore')]:
        axs[0].scatter(np.array([x['mean_pairwise_cosine'] for x in data])[order],y,color=color,s=22,label=label)
    for key,color,label in [('within_wording_mean_cosine','#168b82','Same wording, different scenes'),('across_wording_mean_cosine','#c18b44','Different wording families')]:
        axs[1].scatter(np.array([x[key] for x in sg])[order],y,color=color,s=22,label=label)
    for key,color,label in [('context_resampling','#168b82','Resample scenes only'),('crossed_resampling','#c18b44','Resample scenes + wordings')]:
        axs[2].scatter(np.array([x[key]['radius95_degrees'] for x in sg])[order],y,color=color,s=22,label=label)
    axs[0].set_yticks(y,np.array([nice(n) for n in names])[order],fontsize=9);axs[0].invert_yaxis()
    axs[0].set_title('Individual contrast directions');axs[0].set_xlabel('Mean pairwise cosine (higher = agreement)')
    axs[1].set_title('SigLIP: where disagreement arises');axs[1].set_xlabel('Mean cosine within / across wordings')
    axs[2].set_title('SigLIP: uncertainty of the mean direction');axs[2].set_xlabel('95th-percentile angular shift (degrees)')
    for ax in axs:ax.grid(axis='x',alpha=.2);ax.legend(fontsize=7,loc='lower right')
    fig.suptitle('Do the 24 contrasting description pairs agree?',fontsize=16)
    fig.text(.02,.015,'Three wording families × eight scenes. Angular ranges are authored-bank resampling diagnostics, not calibrated population confidence cones.',fontsize=9)
    fig.tight_layout(rect=[0,.04,1,.96]);save(fig,'direction-agreement')

    grams=np.load(folder/'direction-gram-matrices.npz')['siglip']
    choices=['color_warmth','monochrome','anatomical_coherence','legible_text','shadow_consistency','subject_separation']
    fig,axs=plt.subplots(2,3,figsize=(11,8.5))
    for ax,name in zip(axs.flat,choices):
        i=names.index(name);r=sg[i]
        im=ax.imshow(grams[i],vmin=-1,vmax=1,cmap='RdBu_r')
        for v in [7.5,15.5]:ax.axhline(v,color='black',lw=.8);ax.axvline(v,color='black',lw=.8)
        ax.set_xticks([3.5,11.5,19.5],['Wording 1','Wording 2','Wording 3'],fontsize=8)
        ax.set_yticks([3.5,11.5,19.5],['Wording 1','Wording 2','Wording 3'],fontsize=8)
        ax.set_title(f'{nice(name)}\nWithin {r["within_wording_mean_cosine"]:.2f} · Across {r["across_wording_mean_cosine"]:.2f}',fontsize=11)
    fig.suptitle('Agreement forms wording clusters for weaker concepts',fontsize=16)
    fig.subplots_adjust(left=.08,right=.89,bottom=.09,top=.89,hspace=.38,wspace=.4)
    fig.colorbar(im,cax=fig.add_axes([.92,.15,.018,.65]),label='Cosine between normalized contrast directions')
    fig.text(.02,.025,'Each cell compares two of the 24 directions. Red = aligned; white = nearly orthogonal; blue = opposed. Diagonal self-pairs excluded from summaries.',fontsize=8)
    save(fig,'wording-clusters')

    esc=html.escape
    def fmt(point,ci,digits=3,scale=1):
        return f'{scale*point:.{digits}f} [{scale*ci[0]:.{digits}f}, {scale*ci[1]:.{digits}f}]'
    intervals=''
    for label,m in zip(short,models):
        z=b['models'][m]
        intervals+='<tr><td>'+label+'</td>'+''.join('<td>'+fmt(z[k]['estimate'],z[k]['ci95'])+'</td>' for k in ['r2_concept_gain_over_native','r2_concept_gain_over_random'])+'</tr>'
    agreement_rows=''
    for i in order:
        z=sg[i]
        agreement_rows+=f'<tr><td>{esc(nice(z["concept"]))}</td><td>{z["mean_pairwise_cosine"]:.3f}</td><td>{pk[i]["mean_pairwise_cosine"]:.3f}</td><td>{z["within_wording_mean_cosine"]:.3f}</td><td>{z["across_wording_mean_cosine"]:.3f}</td><td>{z["negative_pairwise_fraction"]:.1%}</td><td>{z["context_resampling"]["radius95_degrees"]:.1f}°</td><td>{z["crossed_resampling"]["radius95_degrees"]:.1f}°</td></tr>'
    details=''
    for n in choices:
        z=sg[names.index(n)];items=''
        for pair in z['worst_pairs']:
            items+=f'<li><b>Alignment with the other 23 pairs: {pair["agreement_with_other_pairs"]:.3f}</b><br>Positive: {esc(pair["positive"])}<br>Negative: {esc(pair["negative"])}</li>'
        details+=f'<details><summary>{esc(nice(n))}: three least-agreeing description pairs</summary><ul>{items}</ul></details>'
    original=''
    for z in d['encoders'].get('original_pilot_pickscore',[]):
        i=names.index(z['concept'])
        original+=f'<tr><td>{nice(z["concept"])}</td><td>{z["mean_pairwise_cosine"]:.3f}</td><td>{pk[i]["mean_pairwise_cosine"]:.3f}</td><td>{z["minimum_wording_holdout_cosine"]:.3f}</td></tr>'
    reg=b['regularized_minus_scratch_pair_accuracy']
    section=f'''<section id="uncertainty"><h2>Confidence bounds and prompt agreement</h2>
<p><b>Added locally from saved embeddings and scores; no additional cloud run.</b> Main confidence bounds use 2,500 whole-prompt bootstrap resamples. Repeated image comparisons under one prompt remain together. These intervals condition on the selected checkpoints, the concept bank and fitted explanatory regressions; they omit variation from retraining, choosing a different bank or selecting checkpoints.</p>
<img src="uncertainty/confidence-summary.png"><p>Accuracy uses 1,472 validation prompt clusters. Explanatory R² uses 442 evaluation prompt clusters. Random controls in these confidence plots use the original frozen seed 329; the separate 20-seed range is not a confidence interval.</p>
<table><tr><th>Head</th><th>Concept R² gain over native [95% CI]</th><th>Concept R² gain over random [95% CI]</th></tr>{intervals}</table>
<p>Gains use paired resampling: compare both predictors on the same resampled prompts. Overlap between two separate intervals is not a test of their difference. Regularized minus scratch accuracy is {fmt(reg['estimate'],reg['ci95'],2,100)} percentage points, so its interval includes zero.</p>
<img src="uncertainty/correlation-bounds.png"><p>Narrow intervals are pointwise 95% intervals. Pale bands use a bootstrap maximum standardized deviation over all 40 concepts within a head, providing approximate simultaneous 95% coverage conditional on the bank. They do not cover every model comparison or remove prior model-selection effects. Learned and full local-sensitivity intervals use 64 prompt clusters.</p>
<h3>Do the descriptions agree on a direction?</h3>
<p>For each pair, δₖ = normalized e(d⁺ₖ) − normalized e(d⁻ₖ). We compare δₖ/‖δₖ‖ across pairs; the analysis axis remains normalize(mean δₖ). Cosine 1 means identical direction, 0 means orthogonal, and a negative value means opposing directions. Description-to-description similarity alone is misleading because common scene words can dominate it. Positive axis orientation does not mean better quality.</p>
<p><b>The weaker concepts cluster by phrasing.</b> For subject separation, same-wording directions across scenes have mean cosine .662, but different wording families average −.005. About 30% of all pairwise comparisons oppose one another. Color warmth is much more coherent: .888 within wording and .710 across wording. Anatomy and legible text are intermediate: their reward associations survive wording changes, but their geometric directions are not interchangeable.</p>
<img src="uncertainty/wording-clusters.png"><img src="uncertainty/direction-agreement.png">
<p>The angular diagnostic independently resamples the eight scenes and the three wording families and measures the angle of the new mean direction from the observed mean. We show the 95th percentile of that angle, plus a scene-only counterpart. These are <b>bank-resampling dispersion measures, not calibrated population confidence cones</b>: the bank was deliberately authored and has only three wording families. For warmth the radii are 7.9° (scenes) and 25.2° (scenes + phrasing); for subject separation, 18.0° and 58.5°. Adding many scenes with the same phrases cannot resolve disagreement between phrases.</p>
<details><summary>All 40 concepts: agreement and angular dispersion</summary><table><tr><th>Concept</th><th>SigLIP mean cosine</th><th>PickScore mean cosine</th><th>Same wording</th><th>Different wording</th><th>Opposed pairs</th><th>Scene-only 95th angle</th><th>Crossed 95th angle</th></tr>{agreement_rows}</table></details>
{details}
<details><summary>Original eight-pair pilot bank</summary><p>The original bank was also checked. Wording and scene were not fully crossed, so their effects cannot be separated. The larger bank uses different descriptions; this is a descriptive comparison, not a controlled improvement estimate.</p><table><tr><th>Concept</th><th>Original mean direction cosine</th><th>Expanded mean direction cosine</th><th>Original worst wording holdout cosine</th></tr>{original}</table></details>
<p><b>Interpretation:</b> confidence in an observed reward association and agreement about what a concept means are separate. A statistically stable correlation can coexist with a wording-sensitive semantic axis. Next, additional independently authored wording families and controlled image edits would test that ambiguity.</p>
<p>Machine-readable <a href="uncertainty/confidence-bounds.json">confidence bounds</a> and <a href="uncertainty/direction-agreement.json">direction agreement, angular spread and exact example prompts</a> are saved alongside these figures.</p></section>'''
    (folder/'report-section.html').write_text(section)
    return section
