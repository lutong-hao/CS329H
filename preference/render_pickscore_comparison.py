"""Render the PickScore extension without touching checkpoints or image caches."""
import argparse
import html
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def interval(value, scale=1, digits=3):
    lo,hi=np.array(value['ci95'])*scale
    return f'{value["estimate"]*scale:.{digits}f} [{lo:.{digits}f}, {hi:.{digits}f}]'


def main():
    p=argparse.ArgumentParser();p.add_argument('folder',type=Path);a=p.parse_args();out=a.folder
    read=lambda n:json.loads((out/n).read_text())
    r=read('analysis.json');names=r['models'];concepts=r['concepts'];esc=html.escape
    accuracy=r['accuracy']['pair_weighted'];av=np.array(accuracy['estimate'])*100;aci=np.array(accuracy['ci95'])*100
    fig,ax=plt.subplots(figsize=(9,4.5));xx=np.arange(len(names))
    ax.bar(xx,av,color=['#94a3b8','#548fa8','#168b82','#61a898','#bd7c31'])
    ax.vlines(xx,aci[:,0],aci[:,1],color='#222',lw=1.6)
    for i,v in enumerate(av):ax.text(i,aci[i,1]+.6,f'{v:.2f}%',ha='center')
    ax.set_xticks(xx,names);ax.set_ylim(max(0,min(aci[:,0])-8),min(100,max(aci[:,1])+6));ax.set_ylabel('Human-preference agreement (%)')
    ax.set_title('PickScore and trained models on the identical 6,000 image pairs')
    fig.text(.02,.02,'Pair-weighted accuracy; 95% whole-prompt bootstrap intervals. Selected validation data, not a fresh test set.',fontsize=9)
    fig.tight_layout(rect=[0,.04,1,1]);fig.savefig(out/'accuracy.png',dpi=170);fig.savefig(out/'accuracy.pdf');plt.close(fig)
    correlations=np.array([r['correlations']['siglip_readouts'][n]['estimate'] for n in names]).T
    own=np.array(r['correlations']['pickscore_readouts']['PickScore']['estimate'])
    ix=np.argsort(np.max(abs(correlations[:,1:]),axis=1))[::-1]
    fig,(ax,bx)=plt.subplots(1,2,figsize=(12,13),gridspec_kw={'width_ratios':[4,1.5]})
    lim=max(abs(correlations).max(),abs(own).max());im=ax.imshow(correlations[ix],aspect='auto',cmap='RdBu_r',vmin=-lim,vmax=lim)
    ax.set_yticks(range(40),[n.replace('_',' ') for n in np.array(concepts)[ix]],fontsize=9);ax.set_xticks(range(5),names,rotation=25,ha='right')
    for y,k in enumerate(ix):
        for j,n in enumerate(names):
            lo,hi=r['correlations']['siglip_readouts'][n]['simultaneous_ci95'][k]
            ax.text(j,y,f'{correlations[k,j]:.2f}'+('*' if lo>0 or hi<0 else ''),ha='center',va='center',fontsize=8,color='white' if abs(correlations[k,j])>.65*lim else '#222')
    bx.imshow(own[ix,None],aspect='auto',cmap='RdBu_r',vmin=-lim,vmax=lim);bx.set_yticks([]);bx.set_xticks([0],['PickScore'])
    for y,k in enumerate(ix):
        lo,hi=r['correlations']['pickscore_readouts']['PickScore']['simultaneous_ci95'][k]
        bx.text(0,y,f'{own[k]:.2f}'+('*' if lo>0 or hi<0 else ''),ha='center',va='center',fontsize=9,color='white' if abs(own[k])>.65*lim else '#222')
    ax.set_title('Identical SigLIP image readouts\nFull reward margin, including native branch');bx.set_title('PickScore-native\nimage readouts')
    fig.suptitle('Which visual concept proxies track each reward model?',fontsize=16)
    fig.text(.02,.015,'* Approximate 95% simultaneous band excludes zero across 40 concepts within a column. Different readout spaces are not interchangeable.',fontsize=9)
    fig.subplots_adjust(left=.27,right=.95,top=.92,bottom=.08,wspace=.25)
    fig.savefig(out/'concepts.png',dpi=160);fig.savefig(out/'concepts.pdf');plt.close(fig)
    contrasts=r['shared_readout_teacher_contrasts'];delta=np.array(contrasts['estimate']);ci=np.array(contrasts['simultaneous_ci95'])
    fig,axes=plt.subplots(1,3,figsize=(17,6))
    for j,ax in enumerate(axes):
        order=np.argsort(abs(delta[j]))[-8:]
        ax.hlines(range(8),ci[j,order,0],ci[j,order,1],color='#8b99aa',lw=2)
        ax.scatter(delta[j,order],range(8),color='#b57a30');ax.axvline(0,color='#555',lw=.8)
        ax.set_yticks(range(8),[n.replace('_',' ') for n in np.array(concepts)[order]],fontsize=9)
        ax.set_title('PickScore − '+names[j+1]);ax.set_xlabel('Difference in full-reward correlation')
    fig.suptitle('Teacher–student differences with the same semantic measurements',fontsize=16)
    fig.text(.02,.02,'Largest eight differences; approximate simultaneous 95% bands over all 120 contrasts. Fixed models and concept bank.',fontsize=10)
    fig.tight_layout(rect=[0,.06,1,.94]);fig.savefig(out/'paired-concepts.png',dpi=160);fig.savefig(out/'paired-concepts.pdf');plt.close(fig)
    fig,axes=plt.subplots(1,3,figsize=(17,6))
    for j,ax in enumerate(axes):
        result=r['human_oriented_advantage_correlations']['siglip_readouts'][names[j+1]]
        point=np.array(result['estimate']);ci=np.array(result['simultaneous_ci95']);order=np.argsort(abs(point))[-8:]
        ax.hlines(range(8),ci[order,0],ci[order,1],color='#8b99aa',lw=2);ax.scatter(point[order],range(8),color='#187f78')
        ax.axvline(0,color='#555',lw=.8);ax.set_yticks(range(8),[concepts[i].replace('_',' ') for i in order],fontsize=9)
        ax.set_title('Relative to '+names[j+1]);ax.set_xlabel('Correlation with teacher correctness advantage')
    fig.suptitle('Which human-preferred visual differences accompany teacher advantage?',fontsize=15)
    fig.text(.02,.02,'Human-oriented SigLIP readouts; exploratory associations. Approx. simultaneous 95% bands over 40 concepts within each student comparison.',fontsize=9)
    fig.tight_layout(rect=[0,.06,1,.94]);fig.savefig(out/'advantage.png',dpi=160);fig.savefig(out/'advantage.pdf');plt.close(fig)
    agreement=json.loads((out.parent/'uncertainty/direction-agreement.json').read_text())['encoders']['pickscore']
    fig,(ax,bx)=plt.subplots(1,2,figsize=(12,12),gridspec_kw={'width_ratios':[2,1.6]},sharey=True)
    order=np.argsort([v['across_wording_mean_cosine'] for v in agreement]);yy=np.arange(40)
    ax.barh(yy-.17,[agreement[i]['within_wording_mean_cosine'] for i in order],.34,label='Same wording, different scenes',color='#599d96')
    ax.barh(yy+.17,[agreement[i]['across_wording_mean_cosine'] for i in order],.34,label='Different wording',color='#be8b49')
    ax.set_yticks(yy,[concepts[i].replace('_',' ') for i in order],fontsize=9);ax.set_xlabel('Mean cosine between individual contrast directions');ax.legend(fontsize=8)
    family=np.array(r['pickscore_wording_robustness']['correlations']).T
    bx.imshow(family[order],origin='lower',aspect='auto',cmap='RdBu_r',vmin=-max(abs(family).max(),.1),vmax=max(abs(family).max(),.1))
    bx.set_xticks([0,1,2],['Wording 1','Wording 2','Wording 3']);bx.set_title('Actual PickScore reward association\nusing each wording family')
    ax.set_title('Do the PickScore description directions agree?');fig.tight_layout();fig.savefig(out/'wording.png',dpi=160);fig.savefig(out/'wording.pdf');plt.close(fig)
    geometry=r['local_geometry']['squared_sensitivity'];values=np.array(geometry['estimate']);ci=np.array(geometry['ci95']);order=np.argsort(values)[-12:]
    fig,ax=plt.subplots(figsize=(9,6));ax.barh(range(12),values[order],color='#b98039');ax.hlines(range(12),ci[order,0],ci[order,1],color='#222')
    ax.set_yticks(range(12),[concepts[i].replace('_',' ') for i in order]);ax.set_xlabel('Mean squared directional derivative (PickScore pooled coordinates)')
    ax.set_title('Image-conditioned local sensitivity: identical 128 anchors')
    fig.text(.02,.02,'95% prompt-bootstrap bounds. Coordinates differ from the student patch space; magnitudes are not comparable.',fontsize=9)
    fig.tight_layout(rect=[0,.05,1,1]);fig.savefig(out/'geometry.png',dpi=160);fig.savefig(out/'geometry.pdf');plt.close(fig)
    old=json.loads((out.parent/'uncertainty/confidence-bounds.json').read_text())
    reg=[old['models'][c['student']]['r2'] for c in r['comparisons']]+[r['teacher_regression']['siglip_readouts']['r2']]
    vals=np.array([v['estimate'] for v in reg]);cis=np.array([v['ci95'] for v in reg])
    fig,ax=plt.subplots(figsize=(11,5))
    for j,(label,color) in enumerate(zip(['Native SigLIP only','+ 40 concepts','+ 40 random axes'],['#a5b1bd','#168b82','#c18b44'])):
        xx=np.arange(4)+(j-1)*.24;ax.bar(xx,vals[:,j],.23,color=color,label=label)
        ax.vlines(xx,cis[:,j,0],cis[:,j,1],color='#333',lw=1.5)
    ax.set_xticks(range(4),names[1:]);ax.set_ylabel('Held-out reward-margin R²');ax.set_title('Identical explanatory features and prompt split for all four models');ax.legend(fontsize=9)
    fig.text(.02,.02,'Same SigLIP readouts; seed 329 random comparator. 95% prompt-bootstrap intervals with regression fits fixed.',fontsize=9)
    fig.tight_layout(rect=[0,.05,1,1]);fig.savefig(out/'explanation.png',dpi=170);fig.savefig(out/'explanation.pdf');plt.close(fig)
    prompt_accuracy=r['accuracy']['prompt_balanced']
    accuracyrows=''.join(f'<tr><td>{n}</td><td>{interval(dict(estimate=accuracy["estimate"][i],ci95=accuracy["ci95"][i]),100,2)}%</td><td>{interval(dict(estimate=prompt_accuracy["estimate"][i],ci95=prompt_accuracy["ci95"][i]),100,2)}%</td></tr>' for i,n in enumerate(names))
    pairrows=''.join(f'<tr><td>{c["name"]}</td><td>{interval(c["teacher_minus_student_accuracy"],100,2)}</td><td>{c["outcome_counts"][0]}</td><td>{c["outcome_counts"][1]}</td><td>{c["choice_disagreements"]}</td></tr>' for c in r['comparisons'])
    regrows=''
    for space,label in [('siglip_readouts','Same SigLIP readouts'),('pickscore_readouts','PickScore image readouts')]:
        z=r['teacher_regression'][space]
        vals=[interval(dict(estimate=z['r2']['estimate'][i],ci95=z['r2']['ci95'][i])) for i in range(3)]
        regrows+=f'<tr><td>{label}</td>'+''.join(f'<td>{s}</td>' for s in vals)+f'<td>{interval(z["concept_gain_over_random"])}</td></tr>'
    subset=r['untruncated_prompt_subset'];untruncated_text='; '.join(
        f'PickScore − {names[i+1]}: {interval(v,100,2)} pp' for i,v in enumerate(subset['teacher_minus_student_accuracy']))
    subgroup_rows=''
    photo_index=concepts.index('photorealism')
    for label,sub in r['prompt_subgroups'].items():
        val=sub['pickscore_readout_correlation']
        subgroup_rows+=f'<tr><td>{label.replace("_"," ")}</td><td>{sub["prompts"]}</td><td>{interval(dict(estimate=val["estimate"][photo_index],ci95=val["ci95"][photo_index]))}</td></tr>'
    details=''
    for i,c in enumerate(concepts):
        details+=f'<tr><td>{c.replace("_"," ")}</td>'
        for space in ['siglip_readouts','pickscore_readouts']:
            z=r['correlations'][space]['PickScore'];details+=f'<td>{interval(dict(estimate=z["estimate"][i],ci95=z["ci95"][i]))}</td>'
        z=r['cross_encoder_image_readout_agreement'];details+=f'<td>{interval(dict(estimate=z["estimate"][i],ci95=z["ci95"][i]))}</td>'
        details+=f'<td>{agreement[i]["across_wording_mean_cosine"]:.3f}</td><td>{agreement[i]["crossed_resampling"]["radius95_degrees"]:.1f}°</td></tr>'
    cards=''
    if (out/'examples.json').exists():
        for e in read('examples.json')+r.get('prior_diagnostic_examples',[]):
            score='; '.join(f'{n}: {v:+.3f}' for n,v in e['margins'].items())
            if e.get('pickscore_prompt_truncated'):score+='; PickScore prompt truncated to 77 tokens'
            cards+=f'<article id="example-{e["selection_id"]}"><h3>Example {e["selection_id"]}: {esc(e["category"].replace("_"," "))}</h3><p>{esc(e["prompt"])}</p><div class="pair"><img src="{e["images"][0]}" alt="Left image"><img src="{e["images"][1]}" alt="Right image"></div><p>Human-preferred side: <b>{e["human_preferred_side"]}</b>. {esc(e.get("visual_observation",""))}</p><p>Left-minus-right scores: {esc(score)}. Score scales differ; compare signs, not magnitudes.</p><small>{esc(e["selection"])} Pair ID: {e["pair_id"]}</small></article>'
    else:cards='<p>Examples are being visually screened; numerical outcomes above cover all pairs.</p>'
    if (out/'examples.json').exists():
        from PIL import Image
        selected={e['selection_id']:e for e in read('examples.json')}
        if 7 in selected and 17 in selected:
            fig,axes=plt.subplots(2,2,figsize=(10,10))
            for row,n in enumerate([7,17]):
                for side in [0,1]:
                    axes[row,side].imshow(Image.open(out/selected[n]['images'][side]));axes[row,side].axis('off')
                    label=('Human + PickScore' if side==0 else 'All three trained models') if n==7 else ('PickScore' if side==0 else 'Human + all three trained models')
                    axes[row,side].set_title(label,fontsize=12)
            fig.suptitle('Teacher wins and teacher failures',y=.98,fontsize=18)
            fig.text(.5,.51,'Clock counterexample: preference and literal prompt match can diverge',ha='center',fontsize=10)
            fig.text(.5,.015,'Selected pairs; “human” refers to the recorded preference. These are not causal explanations.',ha='center',fontsize=9)
            fig.subplots_adjust(left=.02,right=.98,bottom=.05,top=.91,wspace=.05,hspace=.24)
            fig.savefig(out/'selected-examples.png',dpi=140);fig.savefig(out/'selected-examples.pdf');plt.close(fig)
    precision=read('precision.json');random=r['additional_random_bases']['heldout_r2']
    common_random=[v['r2'][3] for v in r['additional_siglip_random_bases']['records']]
    preprocessing=read('preprocessing.json')
    doc=f'''<!doctype html><html><head><meta charset="utf-8"><title>PickScore teacher–student comparison</title>
<style>body{{font:16px/1.5 system-ui;max-width:1150px;margin:30px auto;padding:24px;color:#182027}}img{{max-width:100%}}.pair{{display:flex;gap:12px}}.pair img{{width:48%;object-fit:contain;max-height:500px}}table{{border-collapse:collapse}}td,th{{padding:7px 12px;border-bottom:1px solid #ddd;text-align:right}}td:first-child{{text-align:left}}.note{{background:#f4efe5;padding:18px}}article{{padding:20px 0;border-top:1px solid #bbb}}</style></head><body>
<p><a href="../report.html">Back to the full semantic report</a></p><h1>PickScore on the same image pairs</h1>
<p>6,000 identical validation pairs · 1,472 prompts · 8,282 unique images · three frozen trained heads · actual image-based PickScore predictions.</p>
<p class="note">“Correct” means matching the recorded human preference. These are selected validation data, not a new test set. PickScore was trained on Pick-a-Pic; overlap with these examples has not been ruled out. “Teacher” denotes a reference model here, not evidence the student heads were trained by distillation. Concept measurements remain unvalidated proxies. No causal feature attribution is claimed.</p>
<p><a href="#examples">Teacher-correct/student-wrong examples</a> · <a href="#semantics">Concept associations</a> · <a href="#wording">Wording agreement</a> · <a href="#geometry">Local geometry</a></p>
<p><a href="subspace/report.html">New: repeat the concept analysis inside the top 64 and 128 reward-sensitive dimensions of PickScore H</a></p><h2>Human-preference agreement and paired comparisons</h2><img src="accuracy.png"><table><tr><th>Model</th><th>Pair-weighted accuracy [95% CI]</th><th>Equal-prompt accuracy [95% CI]</th></tr>{accuracyrows}</table>
<p>Paired teacher-minus-student differences below use the same prompt resamples. Positive values favor PickScore. Accuracy intervals are pointwise, in percentage points.</p>
<table><tr><th>Student</th><th>Teacher − student (pp)</th><th>Teacher correct / student wrong</th><th>Student correct / teacher wrong</th><th>Different choices</th></tr>{pairrows}</table>
<p>PickScore matches humans while <b>all three students fail on {r['teacher_correct_all_students_wrong']} pairs</b>. Conversely, all three students match humans while PickScore fails on {r['teacher_wrong_all_students_correct']} pairs.</p>
<p>PickScore truncates {preprocessing['unique_prompts_truncated']} unique prompts, affecting {preprocessing['validation_pairs_with_truncated_prompt']} pairs. On the remaining {subset['pairs']} pairs / {subset['prompts']} prompts: {untruncated_text}. This is a sensitivity check on a different subset, not a causal test of truncation.</p>
<h2 id="semantics">Semantic associations on real images</h2><p>The left matrix uses identical SigLIP image measurements for every model and each model's full reward. It does not subtract the students' native branch. The right column uses PickScore's own image/text embedding space; its concept names do not make it numerically interchangeable with SigLIP.</p><img src="concepts.png"><img src="paired-concepts.png">
<p class="note"><b>Interpretation limit:</b> None of the 120 paired teacher–student reward-correlation contrasts excludes zero under the simultaneous bands. No individual concept association with correctness advantage survives the 40-concept simultaneous bands within any common-space student comparison.</p><h2>Concepts associated with teacher advantage</h2><img src="advantage.png"><p>For each pair, the concept gap is human-preferred minus rejected image. The target is teacher correctness minus student correctness (−1, 0, +1). Positive correlation means the teacher's relative success is associated with humans preferring more of that proxy. These exploratory associations may be confounded by other visual attributes and do not explain causally why a model made its choice.</p>
<h2>Can concepts explain PickScore reward margins?</h2><img src="explanation.png"><p>The original 1,030 fit / 442 evaluation prompt split is retained. The baseline is native SigLIP for both readout spaces. Regressing PickScore on its own exact score would be tautological. These R² values explain rewards, not human correctness.</p>
<table><tr><th>Readout space</th><th>Native SigLIP only</th><th>+ 40 concepts</th><th>+ 40 random axes</th><th>Paired gain over random</th></tr>{regrows}</table>
<p>Intervals resample evaluation prompts with fits held fixed. Twenty additional PickScore-space random bases have R² range {min(random):.3f}–{max(random):.3f}; the same 20 extra SigLIP-space bases used for the students give teacher R² range {min(common_random):.3f}–{max(common_random):.3f}. These ranges describe basis variability, not confidence intervals. The student random-control results were independently reproduced from cached image features.</p>
<p class="note"><b>The named bank is not validated as a special explanation of PickScore.</b> Concepts beat the seed-329 random control in the common SigLIP readout space, but in PickScore's own space their paired R² gain over random is −0.006 [−0.057, +0.045]. Generic image directions explain just as much in that comparison.</p><h2>Prompt intent: photography versus illustration</h2><p>Exploratory keyword-defined subgroups on explanatory evaluation prompts; groups can overlap. Correlations below use PickScore's own photorealism readout and actual reward margins, with pointwise prompt-bootstrap bounds.</p><table><tr><th>Request subgroup</th><th>Prompts</th><th>Photorealism correlation [95% CI]</th></tr>{subgroup_rows}</table>
<h2 id="wording">Do PickScore's contrast descriptions agree?</h2><img src="wording.png"><p>Agreement compares positive-minus-negative directions, not similarities between raw sentences. Three wording families crossed with eight scenes. The angular radius below is a bank-resampling dispersion diagnostic, not a calibrated confidence cone for arbitrary language.</p>
<h2 id="geometry">Image-conditioned local geometry</h2><img src="geometry.png"><p>The probe differentiates PickScore through its learned visual projection and normalization at each actual image's pooled CLS representation. It uses the same 128 anchors / 64 prompts as the student study. This differs from the earlier <a href="../run/full/pickscore-control.json">prompt-only ambient control</a>. PickScore has no additive native/learned branch decomposition. Its pooled coordinates differ from the student patch-token coordinates, so raw sensitivity magnitudes must not be compared across models.</p>
<h2>All PickScore concept results</h2><p>Cross-encoder agreement correlates each concept's image-pair measurements in SigLIP and PickScore on the same held-out explanatory prompts. It tests whether identically named probes agree about real image differences; it does not compare feature vectors across incompatible spaces. Table intervals are pointwise; simultaneous bands are saved in the numerical results.</p><table><tr><th>Concept</th><th>Common SigLIP readout correlation</th><th>PickScore readout correlation</th><th>Cross-encoder image agreement</th><th>Across-wording cosine</th><th>95% angular dispersion</th></tr>{details}</table>
<h2 id="examples">Inspected diagnostic examples</h2><p>New selections use at most one pair per explanatory evaluation prompt; three earlier diagnostic examples are revisited separately. They are illustrative selections, not a representative sample; counts above include the entire validation set. Visual observations are hypotheses about visible differences, not causal explanations of the scores.</p>{cards}
<h2>Reproducibility and precision</h2><p>Offline checkpoint and original image files; no training. BF16 image encoding with FP32 projection and scoring. {precision['initial_near_tie_pairs']} initially close pairs had both images recomputed in FP32, covering {precision['fp32_images']} unique images and changing {precision['decision_flips_after_refinement']} pairwise decisions.</p>
<p>2,500 whole-prompt bootstrap draws; checkpoint, concept-bank, selection, and training-seed uncertainty excluded. <a href="analysis.json">Numerical analysis</a> · <a href="identity.json">Input and checkpoint hashes</a> · <a href="execution.json">Completion and cost receipt</a> · <a href="verification.json">Independent numerical audit</a> · <a href="geometry-protocol.json">Geometry protocol</a> · <a href="protocol.json">Budget and run protocol</a>.</p>
<p>Reference scoring follows the <a href="https://huggingface.co/yuvalkirstain/PickScore_v1">official PickScore model card</a>. These results do not establish uncontaminated held-out teacher performance.</p></body></html>'''
    (out/'report.html').write_text(doc)
    section=f'''<section id="pickscore"><h2>PickScore teacher–student comparison</h2><p>PickScore is now evaluated on the same 6,000 image pairs. Its human-preference accuracy is <b>{interval(dict(estimate=accuracy['estimate'][4],ci95=accuracy['ci95'][4]),100,2)}%</b>. It matches the human choice while all three trained heads fail on {r['teacher_correct_all_students_wrong']} pairs; the reverse occurs on {r['teacher_wrong_all_students_correct']} pairs.</p><p><a href="pickscore/report.html">Open the full PickScore comparison, concept analyses, confidence bounds, and inspected examples</a></p><img src="pickscore/accuracy.png" alt="PickScore and all trained reward models on the same image pairs"><p>The earlier PickScore text-only control is retained below as a separate experiment. The new comparison uses actual image scores. Selected validation data and possible teacher-training overlap limit generalization claims.</p></section>'''
    (out/'report-section.html').write_text(section)
    print(out/'report.html')


if __name__=='__main__':main()
