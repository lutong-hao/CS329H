"""Cached-data controls requested by the research revision memo; no model training.

All bases are fitted using the existing explanation-fit prompts. Evaluation
uses the original disjoint prompts. The empirical two-image decomposition
does not identify population within-prompt covariance.
"""
from pathlib import Path
import argparse
import json
import numpy as np
from semantic_statistics import grouped, unit
from analyze_pickscore_subspace import reward_gradient, mapped_basis


def basis(x, k=256):
    eigenvalues, u = np.linalg.eigh(x.T@x/len(x))
    return eigenvalues[::-1], u[:, ::-1][:, :k]


def bounds(point, draws):
    return dict(estimate=np.asarray(point).tolist(),
                ci95=np.quantile(draws, [.025,.975], axis=0).T.tolist())


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--out',type=Path,required=True)
    ap.add_argument('--split-repetitions',type=int,default=10)
    args=ap.parse_args();out=args.out;out.mkdir(parents=True,exist_ok=True)
    root=Path(__file__).resolve().parents[1]
    src=root/'output/preference/semantic-expanded';run=src/'run/full';teacher=src/'pickscore'
    c=np.load(teacher/'subspace/pooled-inputs.npz');s=np.load(teacher/'teacher-scores.npz')
    text=np.load(run/'pickscore-text.npz');old=np.load(out/'interpretability_arrays.npz')
    rows=[json.loads(l) for l in (run/'validation-rows.jsonl').read_text().splitlines()]
    ids=s['prompt_ids'];fit=np.array([r['explanation_fit'] for r in rows]);held=~fit
    assert not set(ids[fit])&set(ids[held])
    np.testing.assert_array_equal(s['pair_ids'],[r['pair_id'] for r in rows])
    np.testing.assert_array_equal(c['image_keys'],s['image_keys'])
    _,first=np.unique(ids,return_index=True);first=first[np.argsort(ids[first])]
    image_indices=s['image_indices'];anchors=image_indices[first].reshape(-1)
    af=np.repeat(fit[first],2);aids=np.repeat(ids[first],2)
    lookup={p:i for i,p in enumerate(text['prompt_ids'])};te=text['prompt_embeddings']
    t=np.stack([te[lookup[p]] for p in ids]).astype(float)
    v=c['pooled'].astype(float);w=c['visual_projection'].astype(float);tau=float(text['logit_scale'])
    z=unit(v@w.T);g=reward_gradient(v[anchors],w,np.repeat(t[first],2,axis=0),tau)
    gf,ge=g[af],g[~af];eval_ids=aids[~af];pair_ids=ids[held]
    np.testing.assert_array_equal(np.unique(eval_ids),np.unique(pair_ids))
    boot=np.random.default_rng(20261205).multinomial(442,np.full(442,1/442),size=2500)/442
    eg=grouped(np.sum(ge**2,axis=1)[:,None],eval_ids)[:,0]
    xe=v[anchors[~af]];xc=xe-xe.mean(0)
    xm=grouped(xc,eval_ids);x2=grouped(np.sum(xc**2,axis=1)[:,None],eval_ids)[:,0]
    xb=boot@xm;var_boot=boot@x2-np.sum(xb**2,axis=1)
    image_delta=z[image_indices[:,0]]-z[image_indices[:,1]]
    full=tau*np.sum(t*image_delta,axis=1);y=s['labels']
    correct=lambda m:np.where(m==0,.5,(m>0)==y)
    metric_names=['human_accuracy','full_sign_agreement','log_loss','brier','relative_margin_mse','mean_abs_margin']

    def margin_stats(m):
        prob=np.exp(-np.logaddexp(0,-m))
        vals=grouped(np.column_stack([correct(m),np.sign(m)==np.sign(full),
            np.logaddexp(0,m)-y*m,(prob-y)**2,(m-full)**2,np.abs(m),full**2])[held],pair_ids)
        point=vals.mean(0);draw=boot@vals
        point[4]/=point[6];draw[:,4]/=draw[:,6]
        result={n:bounds(point[j],draw[:,j]) for j,n in enumerate(metric_names)}
        # Fixed probability bins; descriptive calibration, not fitted calibration.
        _,inv,counts=np.unique(pair_ids,return_inverse=True,return_counts=True)
        weights=1/counts[inv]/len(counts);p=prob[held];truth=y[held]
        bins=np.minimum((p*10).astype(int),9);cal=[];ece=0
        for b in range(10):
            mask=bins==b;mass=weights[mask].sum()
            if not mass:continue
            pred=float(np.average(p[mask],weights=weights[mask]));actual=float(np.average(truth[mask],weights=weights[mask]))
            ece+=mass*abs(pred-actual);cal.append(dict(bin=b,mass=float(mass),mean_probability=pred,observed_rate=actual))
        result.update(ece10=float(ece),calibration_bins=cal)
        return result,vals

    full_stats,full_prompt=margin_stats(full)
    means=gf.reshape(-1,2,1280).mean(1);diff=(gf[::2]-gf[1::2])/2
    hm=means.T@means/len(means);hw=diff.T@diff/len(diff);h=gf.T@gf/len(gf)
    np.testing.assert_allclose(h,hm+hw,rtol=1e-10,atol=1e-12)
    prompt_only=t[first][fit[first]]@w
    pvals,up=basis(prompt_only);mvals,um=basis(means);wvals,uw=basis(diff)
    bases={'gradient':old['pooled_h_basis'],'pca':old['pooled_pca_basis'],
           'prompt_only':up,'prompt_mean':um,'within_prompt':uw}
    axes=unit((unit(text['positive'])-unit(text['negative'])).mean(1))
    concept_delta=unit(text['positive'])-unit(text['negative'])
    results={};prompt_metrics={};energy_draws={};var_draws={}
    rank_grid=np.arange(1,257)
    def evaluate(name,u,bootstrap=True):
        result={}
        proj=ge@u
        curve=grouped(np.cumsum(proj**2,axis=1),eval_ids)
        for k in [64,128]:
            uk=u[:,:k];q=mapped_basis(w,uk)
            np.testing.assert_allclose(q.T@q,np.eye(k),atol=1e-10)
            energy=curve[:,k-1];eb=(boot@energy)/(boot@eg) if bootstrap else None
            xx=xc@uk;xx2=grouped(np.sum(xx**2,axis=1)[:,None],eval_ids)[:,0]
            variance=float(xx2.mean()/x2.mean())
            vb=(boot@xx2-np.sum((xb@uk)**2,axis=1))/var_boot if bootstrap else None
            margin=tau*np.sum((t@q)*(image_delta@q),axis=1)
            ms,per_prompt=margin_stats(margin)
            complement,comp_prompt=margin_stats(full-margin)
            accuracy_change=per_prompt[:,0]-full_prompt[:,0]
            ms['human_minus_full']=bounds(accuracy_change.mean(),boot@accuracy_change)
            result[str(k)]=dict(reward_energy=bounds(energy.mean()/eg.mean(),eb) if bootstrap else dict(estimate=float(energy.mean()/eg.mean())),
                feature_variance=bounds(variance,vb) if bootstrap else dict(estimate=variance),
                shared_rank=k,margin=ms,complement=complement,concept_alignment=np.sum((axes@q)**2,axis=1).tolist())
            prompt_metrics[name,k]=per_prompt
            if bootstrap: energy_draws[name,k]=eb;var_draws[name,k]=vb
        result['coverage_curve']=(curve.mean(0)/eg.mean()).tolist()
        return result

    for name,u in bases.items():
        results[name]=evaluate(name,u)
        print('BASIS',name,'coverage64',results[name]['64']['reward_energy']['estimate'],
              'variance64',results[name]['64']['feature_variance']['estimate'],
              'human64',results[name]['64']['margin']['human_accuracy']['estimate'],flush=True)
    controls=[]
    for seed in range(329,349):
        u,_=np.linalg.qr(np.random.default_rng(seed).normal(size=(1280,256)),mode='reduced')
        name='random_'+str(seed);controls.append(evaluate(name,u,bootstrap=False))
    random_summary={}
    for k in [64,128]:
        vals=np.stack([prompt_metrics['random_'+str(seed),k] for seed in range(329,349)])
        averaged=vals.mean(0);av=averaged.mean(0);draw=boot@averaged
        av[4]/=av[6];draw[:,4]/=draw[:,6]
        random_summary[str(k)]=dict(
            reward_energy=dict(mean=float(np.mean([r[str(k)]['reward_energy']['estimate'] for r in controls])),expectation=k/1280),
            feature_variance=dict(mean=float(np.mean([r[str(k)]['feature_variance']['estimate'] for r in controls])),expectation=k/1280),
            margin={n:bounds(av[j],draw[:,j]) for j,n in enumerate(metric_names)},
            accuracy_seed_range=np.quantile(vals[:,:,0].mean(1),[.025,.975]).tolist())
        random_summary[str(k)]['margin']['human_minus_full']=bounds((averaged[:,0]-full_prompt[:,0]).mean(),boot@(averaged[:,0]-full_prompt[:,0]))
        prompt_metrics['random_mean',k]=averaged
    paired={}
    for k in [64,128]:
        paired[str(k)]={}
        for control in ['pca','prompt_only','prompt_mean','within_prompt','random_mean']:
            difference=prompt_metrics['gradient',k][:,0]-prompt_metrics[control,k][:,0]
            paired[str(k)][control]=bounds(difference.mean(),boot@difference)
            for column,metric in [(1,'full_sign_agreement'),(2,'log_loss'),(3,'brier')]:
                delta=prompt_metrics['gradient',k][:,column]-prompt_metrics[control,k][:,column]
                paired[str(k)][control][metric+'_difference']=bounds(delta.mean(),boot@delta)
            if control in bases:
                paired[str(k)][control]['reward_energy_difference']=bounds(results['gradient'][str(k)]['reward_energy']['estimate']-results[control][str(k)]['reward_energy']['estimate'],energy_draws['gradient',k]-energy_draws[control,k])
    # Empirical decomposition on the evaluation set, with two images per prompt.
    e_means=ge.reshape(-1,2,1280).mean(1);e_diff=(ge[::2]-ge[1::2])/2
    e_mean2=np.sum(e_means**2,axis=1);e_diff2=np.sum(e_diff**2,axis=1)
    np.testing.assert_allclose(e_mean2+e_diff2,eg,atol=1e-12)
    cosine=np.sum(ge[::2]*ge[1::2],axis=1)/(np.linalg.norm(ge[::2],axis=1)*np.linalg.norm(ge[1::2],axis=1))
    grand=np.sum(gf.mean(0)**2)/np.trace(h)
    decomposition=dict(fit_mean_trace_share=float(np.trace(hm)/np.trace(h)),fit_within_trace_share=float(np.trace(hw)/np.trace(h)),
        fit_grand_mean_trace_share=float(grand),fit_between_centered_prompt_mean_share=float(np.trace(hm)/np.trace(h)-grand),
        held_mean_trace_share=bounds(e_mean2.mean()/eg.mean(),(boot@e_mean2)/(boot@eg)),
        held_within_trace_share=bounds(e_diff2.mean()/eg.mean(),(boot@e_diff2)/(boot@eg)),
        held_pair_gradient_cosine_quantiles=np.quantile(cosine,[0,.05,.5,.95,1]).tolist(),
        held_pair_negative_cosine_fraction=float(np.mean(cosine<0)),
        warning='Exact empirical decomposition using only two observed images per prompt; prompt means contain sampling variation and within-prompt covariance is not unbiased population covariance.',
        mean_cumulative=(np.cumsum(mvals)/mvals.sum()).tolist(),within_cumulative=(np.cumsum(wvals)/wvals.sum()).tolist())
    print('DECOMPOSITION', {k:v for k,v in decomposition.items() if 'cumulative' not in k},flush=True)
    # Repeated disjoint fitting subsets. Ranges are across fitting splits, not CIs.
    stability=[];rng=np.random.default_rng(7712026);gf_pair=gf.reshape(-1,2,1280)
    for n in [128,256,512]:
        for repetition in range(args.split_repetitions):
            selected=rng.permutation(len(gf_pair))[:2*n]
            left,right=selected[:n],selected[n:]
            _,ul=basis(gf_pair[left].reshape(-1,1280),128)
            _,ur=basis(gf_pair[right].reshape(-1,1280),128)
            entry=dict(fit_prompts_per_basis=n,repetition=repetition,ranks={})
            for k in [64,128]:
                overlap=np.sum((ul[:,:k].T@ur[:,:k])**2)/k
                cov=[np.sum((ge@u[:,:k])**2)/np.sum(ge**2) for u in [ul,ur]]
                entry['ranks'][str(k)]=dict(mean_squared_principal_cosine=float(overlap),held_coverage=cov,independent_random_overlap=k/1280)
            stability.append(entry)
        print('STABILITY fit prompts',n,'repetitions',args.split_repetitions,flush=True)
    # Wording-family spread in signed enrichment, without treating wordings as IID.
    bank=json.loads((run/'concept-bank.json').read_text())
    family_axes=[]
    for a,record in enumerate(bank['concepts']):
        families=np.array([r['wording_id'] for r in record['pairs']])
        family_axes.append(np.stack([unit(concept_delta[a,families==f].mean(0)) for f in sorted(set(families))]))
    family_axes=np.array(family_axes)
    enrich={}
    for k in [64,128]:
        qg=mapped_basis(w,bases['gradient'][:,:k]);qp=mapped_basis(w,bases['pca'][:,:k])
        per_family=np.sum((family_axes@qg)**2,axis=-1)-np.sum((family_axes@qp)**2,axis=-1)
        enrich[str(k)]=dict(estimate=(np.array(results['gradient'][str(k)]['concept_alignment'])-np.array(results['pca'][str(k)]['concept_alignment'])).tolist(),
            family_enrichment=per_family.tolist(),family_min=per_family.min(1).tolist(),family_max=per_family.max(1).tolist(),
            note='Three authored wording families; min/max are sensitivity ranges, not confidence intervals.')
    examples=json.loads((run/'examples.json').read_text());pick_examples=[]
    for selection in [15,13]:
        item=next(x for x in examples if x['selection_id']==selection);i=item['validation_index']
        key='color_saturation' if selection==15 else 'photorealism'
        concepts=json.loads((run/'associations.json').read_text())['concepts']
        values=z[image_indices[i]]@axes[concepts.index(key)]
        pick_examples.append(dict(selection_id=selection,concept=key,pair_id=item['pair_id'],prompt=item['prompt'],
            image_paths=item['images'],scores_original_order=values.tolist(),lower_to_higher_order=np.argsort(values).tolist(),
            note='Existing SigLIP-selected examples rescored using PickScore; not representative or controlled edits.'))
    fit_label_mean=float(grouped(y[fit,None],ids[fit]).mean())
    chosen_side=int(fit_label_mean>=.5)
    side_correct=grouped((y[held]==chosen_side).astype(float)[:,None],pair_ids)[:,0]
    result=dict(status='completed',ranks=[64,128],fit_prompts=1030,evaluation_prompts=442,evaluation_pairs=int(held.sum()),
        majority_side_control=dict(side_chosen_on_fit=chosen_side,fit_positive_label_fraction=fit_label_mean,
            held_accuracy=bounds(side_correct.mean(),boot@side_correct),note='Side imbalance control; no claim that 50% is the strongest trivial predictor.'),
        protocol=dict(variance='Held-image covariance centered at the held-image mean, with prompt-bootstrap recentering per draw; bases fit only on fit prompts.',
            margin='Exact shared-coordinate projection after Q=orth(W U); fixed original scale, no renormalization, temperature fitting, or reward-head retraining.',
            random='Average metric of 20 individual random subspaces, not predictions from an ensemble; seed spread and prompt uncertainty kept separate.',
            intervals='2500 equal-prompt bootstrap draws conditional on bases. Split-study ranges describe repeated disjoint fit subsets, not population confidence intervals.',
            sample_size='Ten paired disjoint fitting subsets at each of 128,256,512 prompts; evaluation prompts always unchanged.',
            prompt_only='Uncentered second moment of W^T t(c), one unit text embedding per fitting prompt; no image features or tangent scaling.'),
        full=full_stats,bases=results,random=random_summary,random_seed_results=controls,
        paired_human_differences=paired,decomposition=decomposition,stability=stability,
        concepts=concepts,semantic_enrichment=enrich,pickscore_examples=pick_examples)
    (out/'revision_controls.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    np.savez_compressed(out/'revision_bases.npz',prompt_only=up,prompt_mean=um,within_prompt=uw)
    print('COMPLETE',out/'revision_controls.json',flush=True)


if __name__=='__main__':main()
