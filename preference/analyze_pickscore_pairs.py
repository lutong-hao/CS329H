"""Paired teacher/student statistics and semantic probes from saved scores."""
import argparse
import hashlib
import json
import re
from pathlib import Path
import numpy as np
from semantic_statistics import grouped, ridge_predict, unit, weighted_correlation
from semantic_uncertainty import bounds, cluster_accuracy, correlation_bounds, weights
from compare_semantic_heads import correlation_draws, paired_contrasts


def correctness(margins, labels):
    return np.where(margins==0, .5, (margins>0)==np.asarray(labels)[:, None])


def outcome_counts(student_margin, teacher_margin, labels):
    s=correctness(np.asarray(student_margin)[:,None],labels)[:,0]
    t=correctness(np.asarray(teacher_margin)[:,None],labels)[:,0]
    return np.stack([(t==1)&(s==0),(t==0)&(s==1),(t==1)&(s==1),(t==0)&(s==0),
                     (t==.5)|(s==.5)],axis=1)


def matched_readout_agreement(x, y, ids, draws=2500):
    """Compare matched concept measurements, not vectors in different spaces."""
    moments=grouped(np.stack([x,y,x*x,y*y,x*y],axis=-1),ids)
    def corr(m):
        den=np.sqrt(np.maximum(m[...,2]-m[...,0]**2,0)*np.maximum(m[...,3]-m[...,1]**2,0))
        if np.any(den<1e-15):raise ValueError('Constant concept readout')
        return np.clip((m[...,4]-m[...,0]*m[...,1])/den,-1,1)
    point=corr(moments.mean(0));boot=corr((weights(len(moments),draws)@moments.reshape(len(moments),-1)).reshape(draws,*moments.shape[1:]))
    se=boot.std(0,ddof=1);z=np.divide(abs(boot-point),se,out=np.zeros_like(boot),where=se>1e-12)
    critical=float(np.quantile(z.max(1),.95));result=bounds(point,boot)
    result['simultaneous_ci95']=np.clip(np.column_stack([point-critical*se,point+critical*se]),-1,1).tolist()
    return result


def regression(x, random, native, target, train, ids, draws=2500):
    designs=[native[:,None],np.column_stack([native,x]),np.column_stack([native,random])]
    pred=[ridge_predict(v,target,train,ids)[0] for v in designs]
    held=~train
    moments=grouped(np.column_stack([target[held],target[held]**2]+[(target[held]-v[held])**2 for v in pred]),ids[held])
    def r2(m):return 1-m[...,2:]/(m[...,1]-m[...,0]**2)[...,None]
    point=r2(moments.mean(0));boot=r2(weights(len(moments),draws)@moments)
    return dict(order=['native_siglip_only','native_siglip_plus_concepts','native_siglip_plus_random_seed329'],
        r2=bounds(point,boot),concept_gain_over_native=bounds(point[1]-point[0],boot[:,1]-boot[:,0]),
        concept_gain_over_random=bounds(point[1]-point[2],boot[:,1]-boot[:,2]))


def main():
    p=argparse.ArgumentParser();p.add_argument('--run',type=Path,required=True);p.add_argument('--teacher',type=Path,required=True)
    a=p.parse_args();out=a.teacher
    read=lambda n:json.loads((a.run/n).read_text())
    rows=[json.loads(l) for l in (a.run/'validation-rows.jsonl').read_text().splitlines()]
    d=np.load(a.run/'image-scores.npz');t=np.load(out/'teacher-scores.npz')
    assert t['pair_ids'].tolist()==[r['pair_id'] for r in rows]
    np.testing.assert_array_equal(t['prompt_ids'],d['prompt_ids']);np.testing.assert_array_equal(t['labels'],d['labels'])
    assert np.isfinite(t['scores']).all()
    for i,row in enumerate(rows):
        assert t['image_keys'][t['image_indices'][i]].tolist()==row['images']
    image_prompts={}
    for row in rows:
        for key in row['images']:
            image_prompts.setdefault(key,set()).add(row['prompt'])
    assert all(len(v)==1 for v in image_prompts.values()),'Image reuse across prompt clusters requires a different bootstrap design'
    teacher=t['scores'][:,0]-t['scores'][:,1]
    student=d['scores'][:,:,0]-d['scores'][:,:,1];native=d['native'][:,0]-d['native'][:,1]
    margins=np.column_stack([native,student,teacher]);ids=d['prompt_ids'];labels=d['labels']
    heads=read('checkpoints.json');order=['Native SigLIP','Continuation','Scratch','Regularized','PickScore']
    train=np.array([r['explanation_fit'] for r in rows]);held=~train
    assert not set(ids[held])&set(ids[train])
    correct=correctness(margins,labels);pair,prompt,accboot=cluster_accuracy(correct,ids)
    prompt_correct=grouped(correct,ids);prompt_accuracy_boot=weights(len(prompt_correct))@prompt_correct
    preprocessing=json.loads((out/'preprocessing.json').read_text())
    truncated=np.zeros(len(rows),dtype=bool);truncated[preprocessing['truncated_pair_indices']]=True
    untruncated_accuracy,_,untruncated_boot=cluster_accuracy(correct[~truncated],ids[~truncated])
    concepts=read('associations.json')['concepts'];bank=read('concept-bank.json')
    text=np.load(a.run/'pickscore-text.npz');z=t['embeddings'][t['image_indices']]
    image_diff=z[:,0]-z[:,1];own=image_diff@text['axes'].T
    common=d['semantic'][:,0]-d['semantic'][:,1]
    rng=np.random.default_rng(329);own_random=image_diff@unit(rng.normal(size=text['axes'].shape)).T
    common_random=d['random_scores'][:,0]-d['random_scores'][:,1]
    report=dict(models=order,concepts=concepts,pairs=len(rows),prompts=len(set(ids)),heldout_explanation_prompts=len(set(ids[held])),
        accuracy=dict(pair_weighted=pair,prompt_balanced=prompt),comparisons=[],
        scope='Same archived validation pairs and frozen selected checkpoints; human labels define correct. PickScore is a reference teacher, not evidence these heads were distilled from it. Validation previously selected student checkpoints. PickScore was trained on Pick-a-Pic; overlap with these examples is not ruled out. No new test-set generalization or causal attribution claim. Data intervals condition on models, authored bank and fixed explanatory fits.',
        bootstrap=dict(draws=2500,seed=733,unit='whole prompt',accuracy_intervals='pointwise paired',
            semantic_contrast_bands='approximately simultaneous over 40 concepts × 3 teacher-student comparisons',
            single_model_correlation_bands='approximately simultaneous over 40 concepts within each model/readout space'),
        geometry_coordinate_warning='PickScore pooled CLS coordinates and SigLIP patch coordinates differ. Raw gradient magnitudes cannot be compared across these encoders.')
    report['identity_checks']=dict(pair_ids_labels_prompts_and_image_keys_match=True,
        images_shared_across_distinct_prompt_clusters=0,explanation_fit_and_evaluation_prompts_disjoint=True)
    report['untruncated_prompt_subset']=dict(pairs=int((~truncated).sum()),prompts=len(set(ids[~truncated])),
        accuracy=untruncated_accuracy,teacher_minus_student_accuracy=[bounds(
            correct[~truncated,4].mean()-correct[~truncated,i+1].mean(),untruncated_boot[:,4]-untruncated_boot[:,i+1]) for i in range(3)])
    for i,h in enumerate(heads):
        outcomes=outcome_counts(student[:,i],teacher,labels)
        rates,_,_=cluster_accuracy(outcomes,ids)
        report['comparisons'].append(dict(student=h['name'],name=order[i+1],
            teacher_minus_student_accuracy=bounds(correct[:,4].mean()-correct[:,i+1].mean(),accboot[:,4]-accboot[:,i+1]),
            teacher_minus_student_prompt_balanced_accuracy=bounds(prompt_correct[:,4].mean()-prompt_correct[:,i+1].mean(),prompt_accuracy_boot[:,4]-prompt_accuracy_boot[:,i+1]),
            outcome_order=['teacher_correct_student_wrong','student_correct_teacher_wrong','both_correct','both_wrong','either_tied'],
            outcome_counts=outcomes.sum(0).tolist(),outcome_rates=rates,
            choice_disagreements=int((np.sign(student[:,i])!=np.sign(teacher)).sum()),
            prompt_balanced_margin_correlation=float(weighted_correlation(student[:,i,None],teacher,ids,draws=50)[0][0])))
    report['teacher_correct_all_students_wrong']=int(((correct[:,4]==1)&(correct[:,1:4]==0).all(1)).sum())
    report['teacher_wrong_all_students_correct']=int(((correct[:,4]==0)&(correct[:,1:4]==1).all(1)).sum())
    report['teacher_regression']={
        'siglip_readouts':regression(common,common_random,native,teacher,train,ids),
        'pickscore_readouts':regression(own,own_random,native,teacher,train,ids)}
    report['correlations']={space:{name:correlation_bounds(x[held],margins[held,i],ids[held])
        for i,name in enumerate(order)} for space,x in [('siglip_readouts',common),('pickscore_readouts',own)]}
    # Same SigLIP semantic features for every model: differences isolate target
    # score association changes, without mixing encoder-specific concept measures.
    pts,boots=zip(*(correlation_draws(common[held],margins[held,i],ids[held]) for i in [1,2,3,4]))
    delta,boot,sim,critical=paired_contrasts(pts,boots,[(0,3),(1,3),(2,3)])
    report['shared_readout_teacher_contrasts']=dict(estimate=delta.tolist(),ci95=np.quantile(boot,[.025,.975],axis=0).transpose(1,2,0).tolist(),
        simultaneous_ci95=sim.tolist(),max_standardized_critical=critical)
    report['human_preference_correlations']={space:correlation_bounds(x[held],2*labels[held]-1,ids[held])
        for space,x in [('siglip_readouts',common),('pickscore_readouts',own)]}
    report['cross_encoder_image_readout_agreement']=matched_readout_agreement(common[held],own[held],ids[held])
    report['human_oriented_advantage_correlations']={space:{order[i+1]:correlation_bounds(
        (x*(2*labels-1)[:,None])[held],(correct[:,4]-correct[:,i+1])[held],ids[held])
        for i in range(3)} for space,x in [('siglip_readouts',common),('pickscore_readouts',own)]}
    report['advantage_interpretation']='Correlate human-preferred minus rejected concept readout with teacher correctness minus student correctness (-1, 0, +1). Positive association means relative teacher success is associated with humans preferring more of the proxy. This is exploratory, confounded, and not causal attribution.'
    families=np.array([[p['wording_id'] for p in c['pairs']] for c in bank['concepts']])
    differences=unit(text['positive'])-unit(text['negative']);family_axes=[]
    for family in sorted(set(families.ravel())):
        family_axes.append(np.stack([unit(v[f==family].mean(0)) for v,f in zip(differences,families)]))
    family_corr=np.stack([weighted_correlation(image_diff[held]@ax.T,teacher[held],ids[held],draws=50)[0] for ax in family_axes])
    own_corr=np.array(report['correlations']['pickscore_readouts']['PickScore']['estimate'])
    report['pickscore_wording_robustness']=dict(correlations=family_corr.tolist(),same_sign_all_three=(family_corr*own_corr>0).all(0).tolist(),
        limitation='Three authored wordings; descriptive sensitivity check, not independent replications.')
    additional=[]
    for seed in range(330,350):
        random=image_diff@unit(np.random.default_rng(seed).normal(size=text['axes'].shape)).T
        prediction=ridge_predict(np.column_stack([native,random]),teacher,train,ids)[0]
        m=grouped(np.column_stack([teacher[held],teacher[held]**2,(teacher[held]-prediction[held])**2]),ids[held]).mean(0)
        additional.append(float(1-m[2]/(m[1]-m[0]**2)))
    report['additional_random_bases']=dict(seeds=list(range(330,350)),heldout_r2=additional,
        note='Random-basis variability, not a confidence interval. Same explanatory split; fit and scaling use fit prompts only.')
    cached=np.load(out/'siglip-image-differences.npz')
    np.testing.assert_array_equal(cached['pair_ids'],t['pair_ids'])
    siglip_diff=cached['differences']
    np.testing.assert_allclose(siglip_diff@np.load(a.run/'siglip-text.npz')['axes'].T,common,atol=1e-7)
    random_records=[];targets=margins[:,1:]
    moments=grouped(np.stack([targets[held],targets[held]**2],axis=-1),ids[held]).mean(0)
    variance=moments[:,1]-moments[:,0]**2
    for seed in range(330,350):
        random=siglip_diff@unit(np.random.default_rng(seed).normal(size=(40,siglip_diff.shape[1]))).T
        design=np.column_stack([native,random]);values=[]
        for i in range(4):
            prediction=ridge_predict(design,targets[:,i],train,ids)[0]
            error=grouped(((targets[held,i]-prediction[held])**2)[:,None],ids[held]).mean()
            values.append(float(1-error/variance[i]))
        random_records.append(dict(seed=seed,r2=values))
    reference=np.array([v['r2'] for v in read('random-subspace-robustness.json')['records']])
    repeated=np.array([v['r2'][:3] for v in random_records]);np.testing.assert_allclose(repeated,reference,atol=1e-6)
    report['additional_siglip_random_bases']=dict(models=order[1:],records=random_records,
        maximum_student_replication_error=float(abs(repeated-reference).max()),note='Same 20 extra random bases used in the original three-head analysis; the first three targets independently reproduce archived results. Range is basis variability, not data uncertainty.')
    report['prompt_subgroups']={}
    for name,pattern in [('photo_requested',r'photo|photorealis|realistic'),('illustration_requested',r'cartoon|anime|illustration|painting|watercolor|sketch')]:
        selected=held&np.array([bool(re.search(pattern,r['prompt'],re.I)) for r in rows])
        if len(set(ids[selected]))>=20:
            report['prompt_subgroups'][name]=dict(prompts=len(set(ids[selected])),pairs=int(selected.sum()),
                pickscore_readout_correlation=correlation_bounds(own[selected],teacher[selected],ids[selected]),
                siglip_readout_correlation=correlation_bounds(common[selected],teacher[selected],ids[selected]))
    g=np.load(out/'teacher-geometry.npz');values=grouped(g['projections']**2,g['prompt_ids']);gw=weights(len(values))
    report['local_geometry']=dict(squared_sensitivity=bounds(values.mean(0),gw@values),
        signed_derivative=bounds(grouped(g['projections'],g['prompt_ids']).mean(0),gw@grouped(g['projections'],g['prompt_ids'])),
        gradient_cosine=bounds(grouped(g['projections']/g['reward_norm'][:,None],g['prompt_ids']).mean(0),
            gw@grouped(g['projections']/g['reward_norm'][:,None],g['prompt_ids'])))
    report['prior_diagnostic_examples']=[]
    observations={2:'The left image shows a marching group; the right has three stiff, distorted figures.',
        4:'The left image contains the requested lettering on its top line; the right lettering is garbled.',
        20:'The right portrait has visibly distorted teeth; the left face is more coherent.'}
    for old in read('examples.json'):
        sid=old.get('selection_id')
        if sid not in observations:continue
        i=old['validation_index'];assert old['pair_id']==rows[i]['pair_id']
        report['prior_diagnostic_examples'].append(dict(selection_id='prior-'+str(sid),validation_index=i,
            category='revisited_previous_diagnostic',pair_id=old['pair_id'],prompt=old['prompt'],image_keys=old['image_keys'],
            images=['../run/full/'+name for name in old['images']],human_preferred_side=old['human_preferred_side'],
            margins=dict(zip(order,margins[i].tolist())),pickscore_prompt_truncated=bool(truncated[i]),
            visual_observation=observations[sid],selection='Preselected from the earlier three-model report; shown regardless of whether PickScore is correct.'))
    (out/'analysis.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    # Select examples on explanatory evaluation prompts only, at most one pair
    # per prompt globally. Human preference determines correctness, not confidence.
    safe=np.array([not re.search(r'\b(nude|naked|nudes|nsfw|porn|sex|sexual|topless|breasts|genitals|gore|gory|bikini|lingerie)\b|spreading legs|tentacle monster',r['prompt'],re.I) for r in rows])
    selected=[];used=set()
    def add(category,mask,count,random=False):
        candidates=np.flatnonzero(mask&held&safe)
        if random:candidates=sorted(candidates,key=lambda i:hashlib.sha256(('teacher-329'+rows[i]['pair_id']).encode()).hexdigest())
        else:candidates=sorted(candidates,key=lambda i:-abs(float(teacher[i])))
        taken=0
        for i in candidates:
            if rows[i]['prompt'] in used:continue
            used.add(rows[i]['prompt']);taken+=1
            selected.append(dict(selection_id=len(selected),validation_index=int(i),category=category,
                pair_id=rows[i]['pair_id'],prompt=rows[i]['prompt'],image_keys=rows[i]['images'],
                human_preferred_side='left' if labels[i] else 'right',
                margins=dict(zip(order,margins[i].tolist())),
                pickscore_prompt_truncated=bool(truncated[i]),
                selection='Prompt-deduplicated diagnostic from explanatory evaluation prompts; not representative. Hash order within condition.' if random else 'Largest absolute teacher margin within condition, one pair per prompt; not representative.'))
            if taken>=count:break
    all_wrong=(correct[:,4]==1)&(correct[:,1:4]==0).all(1)
    add('teacher_correct_all_students_wrong',all_wrong,6)
    add('teacher_correct_all_students_wrong_hash_sample',all_wrong,4,True)
    for i,name in enumerate(order[1:4]):add('teacher_correct_'+name.lower()+'_wrong',(correct[:,4]==1)&(correct[:,i+1]==0),2)
    add('teacher_wrong_all_students_correct',(correct[:,4]==0)&(correct[:,1:4]==1).all(1),2)
    for category,pattern in [('text_request',r'\b(sign|text|letter|word|logo|menu)\b'),
                             ('anatomy_request',r'\b(portrait|person|woman|man|horse|dog|cat)\b'),
                             ('count_request',r'\b(two|three|four|five)\b')]:
        requested=np.array([bool(re.search(pattern,row['prompt'],re.I)) for row in rows])
        add('teacher_correct_scratch_wrong_'+category,(correct[:,4]==1)&(correct[:,2]==0)&requested,2)
    for e in selected:
        i=e['validation_index']
        for name,x in [('siglip',common),('pickscore',own)]:
            largest=np.argsort(abs(x[i]))[-5:][::-1]
            e['largest_'+name+'_readout_gaps']={concepts[k]:float(x[i,k]) for k in largest}
        e['readout_gap_interpretation']='Left minus right; names are unvalidated proxies, not causal explanations. Scales differ across encoder spaces.'
    (out/'example-candidates.json').write_text(json.dumps(selected,indent=2)+'\n')
    print(json.dumps(dict(accuracy=pair,comparisons=report['comparisons'],teacher_correct_all_students_wrong=report['teacher_correct_all_students_wrong']),indent=2))


if __name__=='__main__':main()
