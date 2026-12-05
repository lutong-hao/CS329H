"""Center report uncertainty displays on resampling means, without refitting.

Original scientific summaries remain unchanged. This writes a separate display
summary with symmetric mean +/- 1.96 SD bands, plus centered joint bands.
Run --prepare-coverage PROJECT once to export sufficient per-prompt quantities
from frozen caches. Default execution needs only bundled compact inputs.
"""
from pathlib import Path
import argparse, copy, csv, hashlib, json
import numpy as np

OUT=Path(__file__).resolve().parent
E=OUT/'evidence'
read=lambda name:json.loads((E/name).read_text())
sha=lambda path:hashlib.sha256(path.read_bytes()).hexdigest()

def prepare_coverage(project):
    base=project/'output/preference/semantic-expanded'
    paths=dict(features=base/'pickscore/subspace/pooled-inputs.npz',
        scores=base/'pickscore/teacher-scores.npz',texts=base/'run/full/pickscore-text.npz',
        groups=base/'run/full/cv-prompt-groups.json',bases=E/'interpretability_arrays.npz',
        prompt_basis=E/'revision_bases.npz')
    cache=np.load(paths['features']);scores=np.load(paths['scores']);tx=np.load(paths['texts'])
    mapping=json.loads(paths['groups'].read_text())
    np.testing.assert_array_equal(scores['pair_ids'],mapping['pair_ids'])
    ids=scores['prompt_ids'];keys=np.array(mapping['prompt_keys']);fit=np.array(mapping['original_fit'])
    fitting_keys=set(keys[fit])
    held=(~fit)&np.array([k not in fitting_keys for k in keys])
    _,first=np.unique(ids,return_index=True)
    assert held[first].sum()==441
    anchors=scores['image_indices'][first[held[first]]].reshape(-1)
    v=cache['pooled'][anchors].astype(float);w=cache['visual_projection'].astype(float)
    lookup={p:i for i,p in enumerate(tx['prompt_ids'])}
    t=np.repeat(np.stack([tx['prompt_embeddings'][lookup[p]] for p in ids[first[held[first]]]]),2,axis=0).astype(float)
    z=v@w.T;norm=np.linalg.norm(z,axis=1,keepdims=True);z/=norm
    g=float(tx['logit_scale'])*((t-z*np.sum(z*t,axis=1,keepdims=True))/norm)@w
    bases=np.load(paths['bases']);pb=np.load(paths['prompt_basis'])
    payload=dict(total=np.sum(g*g,axis=1).reshape(441,2).mean(1))
    old=read('coverage_prompt_clean.json')
    for name,u in [('gradient',bases['pooled_h_basis']),('pca',bases['pooled_pca_basis']),('prompt_only',pb['prompt_only'])]:
        energy=np.cumsum((g@u[:,:256])**2,axis=1).reshape(441,2,256).mean(1)
        np.testing.assert_allclose(energy.mean(0)/payload['total'].mean(),old['bases'][name]['coverage_curve'],atol=1e-10)
        payload[name]=energy
    np.savez_compressed(E/'coverage_plot_inputs.npz',**payload)
    (E/'coverage_plot_input_provenance.json').write_text(json.dumps(dict(
        source_files={k:dict(path=str(p),sha256=sha(p)) for k,p in paths.items()},
        compact_sha256=sha(E/'coverage_plot_inputs.npz'),
        method='Recomputed analytic held-image gradients and projected them onto stored bases. No model inference, model fitting or basis fitting.',
        checked='Reproduces all 256 original coverage means per basis to 1e-10.'),indent=2)+'\n')

def symmetric(draws):
    mean=np.mean(draws,axis=0);sd=np.std(draws,axis=0,ddof=1)
    bounds=np.stack([mean-1.96*sd,mean+1.96*sd],axis=-1)
    np.testing.assert_allclose(bounds.mean(-1),mean,atol=1e-14)
    return mean,sd,bounds

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--prepare-coverage',type=Path)
    args=parser.parse_args()
    if args.prepare_coverage:prepare_coverage(args.prepare_coverage)
    r=copy.deepcopy(read('linear_heads_repeated.json'))
    metrics=np.load(E/'linear_heads_repeated_prompt_metrics.npz');n=r['prompts']
    weights=np.random.default_rng(202612081).multinomial(n,np.full(n,1/n),size=2500)/n
    draws_by_name={}
    for name,results in r['models'].items():
        values=metrics[name].mean(0)
        draws=(weights@values.reshape(n,-1)).reshape(2500,*values.shape[1:])
        draws_by_name[name]=draws
        mean,sd,bounds=symmetric(draws)
        for ki,(rank,rr) in enumerate(results.items()):
            for mi,metric in enumerate(['accuracy','log_loss']):
                if metric not in rr:continue
                original=rr[metric]
                np.testing.assert_allclose(values[:,ki,mi].mean(),original['estimate'],atol=1e-12)
                np.testing.assert_allclose(np.quantile(draws[:,ki,mi],[.025,.975]),original['ci95'],atol=1e-12)
                original.update(original_estimate=original['estimate'],original_percentile95=original['ci95'],
                    estimate=float(mean[ki,mi]),bootstrap_sd=float(sd[ki,mi]),ci95=bounds[ki,mi].tolist())
    paired=draws_by_name['gradient']-draws_by_name['pca']
    mean,sd,bounds=symmetric(paired)
    critical=np.quantile(np.max(abs((paired-mean)/sd).reshape(2500,-1),axis=1),.95)
    for ki,(rank,rr) in enumerate(r['paired_gradient_minus_pca'].items()):
        for mi,metric in enumerate(['accuracy','log_loss']):
            original=rr[metric]
            np.testing.assert_allclose(np.quantile(paired[:,ki,mi],[.025,.975]),original['ci95'],atol=1e-12)
            original.update(original_estimate=original['estimate'],original_percentile95=original['ci95'],
                original_simultaneous95=original['simultaneous95'],estimate=float(mean[ki,mi]),
                bootstrap_sd=float(sd[ki,mi]),ci95=bounds[ki,mi].tolist(),
                simultaneous95=[float(mean[ki,mi]-critical*sd[ki,mi]),float(mean[ki,mi]+critical*sd[ki,mi])])
    r['simultaneous_critical_value']=float(critical)
    low=[r['ranks'].index(k) for k in [1,2,4,8,16,32]]
    mean,sd,bounds=symmetric(paired[:,low].mean(1))
    for mi,metric in enumerate(['accuracy','log_loss']):
        value=r['low_rank_mean_difference'][metric]
        value.update(original_estimate=value['estimate'],original_percentile95=value['ci95'],
            estimate=float(mean[mi]),bootstrap_sd=float(sd[mi]),ci95=bounds[mi].tolist())
    r['intervals']='Display centers are bootstrap means. Pointwise bands are mean +/- 1.96 bootstrap SD (normal approximation), without dividing SD by sqrt(draw count). Joint bands use a centered max-standardized-deviation critical value over all 32 contrasts. Fits stay fixed.'

    coverage=copy.deepcopy(read('coverage_prompt_clean.json'));data=np.load(E/'coverage_plot_inputs.npz')
    weights=np.random.default_rng(202612092).multinomial(441,np.full(441,1/441),size=2500)/441
    for name,value in coverage['bases'].items():
        draws=(weights@data[name])/(weights@data['total'])[:,None]
        np.testing.assert_allclose(np.quantile(draws,[.025,.975],axis=0).T,value['ci95'],atol=1e-10)
        mean,sd,bounds=symmetric(draws)
        value.update(original_coverage_curve=value['coverage_curve'],original_percentile95=value['ci95'],
            coverage_curve=mean.tolist(),bootstrap_sd=sd.tolist(),ci95=bounds.tolist())
    coverage['intervals']='2500 held-prompt bootstrap ratio draws, fixed bases; displayed bootstrap means +/- 1.96 bootstrap SD.'

    concept=copy.deepcopy(read('concept_alignment_bootstrap.json'))
    draws=np.load(E/'concept_alignment_bootstrap_draws.npz')['draws']
    for i,name in enumerate(['gradient','pca','gradient_minus_pca']):
        mean,sd,bounds=symmetric(draws[:,i]);value=concept[name]
        np.testing.assert_allclose(mean,value['bootstrap_mean'],atol=1e-12)
        value.update(original_estimate=value['estimate'],original_percentile95=value['refit_range95'],
            estimate=mean.tolist(),bootstrap_sd=sd.tolist(),refit_range95=bounds.tolist())
    projected=np.load(E/'concept_basis_inputs.npz')['random_projected_gram']
    random=np.diagonal(projected,axis1=-2,axis2=-1)
    mean,sd,bounds=symmetric(random);value=concept['random']
    np.testing.assert_allclose(mean,value['estimate'],atol=1e-10)
    value.update(original_seed_percentile95=value['seed_range95'],estimate=mean.tolist(),seed_sd=sd.tolist(),seed_range95=bounds.tolist())
    concept['protocol']='Markers: mean of 200 saved prompt-bootstrap basis refits. Whiskers: mean +/- 1.96 refit SD, descriptive normal-reference spread, not calibrated population CIs. Random: 20-seed mean +/- 1.96 seed SD, not an interval for the random mean.'
    h=np.array(concept['gradient']['estimate']);p=np.array(concept['pca']['estimate'])
    result=dict(status='completed',linear=r,coverage=coverage,concept=concept,
        method='Bootstrap means with symmetric normal-approximation intervals; symmetric max-deviation joint bands; symmetric random-seed spread. Original result files preserved.',
        concept_threshold=dict(threshold=.5,gradient_high_pca_low=[n for n,a,b in zip(concept['concepts'],h,p) if a>.5 and b<=.5],
            borderline_concept='three_dimensional_render',borderline_mean=float(h[concept['concepts'].index('three_dimensional_render')])),
        checks=dict(original_head_percentiles_reproduced=True,original_coverage_percentiles_reproduced=True,
            concept_bootstrap_means_reproduced=True,all_pointwise_bounds_symmetric_to_1e_14=True,
            jointly_adjusted_contrasts_excluding_zero=[(k,m) for k,rr in r['paired_gradient_minus_pca'].items() for m,v in rr.items() if not v['simultaneous95'][0]<=0<=v['simultaneous95'][1]],
            model_or_basis_refitting=False))
    (E/'centered_plot_statistics.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    with (E/'centered_selected_concept_cases.csv').open('w') as stream:
        writer=csv.writer(stream)
        writer.writerow(['concept','gradient_bootstrap_mean','pca_bootstrap_mean','gradient_lower','gradient_upper','pca_lower','pca_upper','gradient_high','pca_high'])
        for name in ['photorealism','three_dimensional_render','color_warmth','contrast']:
            i=concept['concepts'].index(name)
            writer.writerow([name,h[i],p[i],*concept['gradient']['refit_range95'][i],
                *concept['pca']['refit_range95'][i],h[i]>.5,p[i]>.5])
    print(json.dumps(dict(rank16=r['paired_gradient_minus_pca']['16'],concept_threshold=result['concept_threshold'],checks=result['checks']),indent=2))

if __name__=='__main__':main()
