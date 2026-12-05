"""Local uncertainty and description-direction agreement from archived arrays.

Data intervals resample whole prompt clusters. Direction resampling is a
sensitivity diagnostic for a small authored bank, not population coverage.
"""
import argparse
import json
from pathlib import Path
import numpy as np
from semantic_statistics import grouped, ridge_predict, unit


def weights(n, draws=2500, seed=733):
    return np.random.default_rng(seed).multinomial(n, np.full(n, 1/n), size=draws)/n


def bounds(point, boot):
    return dict(estimate=np.asarray(point).tolist(),
                ci95=np.quantile(boot, [.025,.975], axis=0).T.tolist())


def cluster_accuracy(correct, ids, draws=2500):
    """Pair-weighted ratio and equal-prompt mean; paired cluster resampling."""
    _, inv, counts=np.unique(ids,return_inverse=True,return_counts=True)
    totals=np.zeros((len(counts),correct.shape[1]));np.add.at(totals,inv,correct)
    w=weights(len(counts),draws)
    pair_boot=(w@totals)/(w@counts)[:,None]
    prompt_boot=w@(totals/counts[:,None])
    return bounds(correct.mean(0),pair_boot),bounds((totals/counts[:,None]).mean(0),prompt_boot),pair_boot


def correlation_bounds(x, y, ids, draws=2500):
    s=grouped(np.stack([x,np.broadcast_to(y[:,None],x.shape),x*x,
        np.broadcast_to(y[:,None]**2,x.shape),x*y[:,None]],axis=-1),ids)
    def corr(z):
        den=np.sqrt(np.maximum(z[...,2]-z[...,0]**2,0)*np.maximum(z[...,3]-z[...,1]**2,0))
        return np.divide(z[...,4]-z[...,0]*z[...,1],den,out=np.zeros_like(den),where=den>1e-15)
    point=corr(s.mean(0));boot=corr((weights(len(s),draws)@s.reshape(len(s),-1)).reshape(draws,*s.shape[1:]))
    se=boot.std(0,ddof=1)
    standardized=np.divide(abs(boot-point),se,out=np.zeros_like(boot),where=se>1e-12)
    critical=float(np.quantile(standardized.max(1),.95))
    result=bounds(point,boot)
    result['simultaneous_ci95']=np.clip(np.column_stack([point-critical*se,point+critical*se]),-1,1).tolist()
    result['max_standardized_critical']=critical
    return result


def angular_spread(gram, resampling_weights):
    """Angles of resampled raw-difference means to the observed mean, in degrees."""
    k=len(gram);reference=np.full(k,1/k)
    original_norm=float(reference@gram@reference)
    boot_norm=np.einsum('bi,bi->b',resampling_weights@gram,resampling_weights)
    valid=(boot_norm>1e-20)&(original_norm>1e-20)
    if not valid.any():
        return dict(radius95_degrees=None,median_degrees=None,degenerate_replicates=len(valid))
    cosine=(resampling_weights[valid]@gram@reference)/np.sqrt(boot_norm[valid]*original_norm)
    angle=np.degrees(np.arccos(np.clip(cosine,-1,1)))
    return dict(radius95_degrees=float(np.quantile(angle,.95)),median_degrees=float(np.median(angle)),
        fraction_over_90_degrees=float((angle>90).mean()),degenerate_replicates=int((~valid).sum()))


def direction_agreement(positive, negative, pairs, draws=2500):
    positive,negative=unit(positive),unit(negative)
    delta=positive-negative;direction=unit(delta);k=len(delta)
    gram=direction@direction.T;raw_gram=delta@delta.T
    f=np.array([p['wording_id'] for p in pairs]);c=np.array([p['context_id'] for p in pairs])
    upper=np.triu(np.ones((k,k),dtype=bool),1)
    same=f[:,None]==f[None,:]
    rest=delta.sum(0)[None,:]-delta
    loo=np.sum(direction*unit(rest),axis=1)
    def holdout(groups):
        values=[]
        for g in np.unique(groups):
            selected=groups==g
            left,right=delta[selected].mean(0),delta[~selected].mean(0)
            values.append(None if min(np.linalg.norm(left),np.linalg.norm(right))<1e-12
                          else float(unit(left)@unit(right)))
        return values
    families=holdout(f);contexts=holdout(c)
    worst=np.argsort(loo)[:3]
    result=dict(pair_count=k,mean_pairwise_cosine=float(gram[upper].mean()),
        pairwise_cosine_5th_95th=np.quantile(gram[upper],[.05,.95]).tolist(),
        negative_pairwise_fraction=float((gram[upper]<0).mean()),
        within_wording_mean_cosine=float(gram[upper&same].mean()),
        across_wording_mean_cosine=float(gram[upper&~same].mean()),
        resultant_length=float(np.linalg.norm(direction.mean(0))),
        raw_difference_coherence=float(np.linalg.norm(delta.mean(0))/np.linalg.norm(delta,axis=1).mean()),
        positive_description_mean_cosine=float((positive@positive.T)[upper].mean()),
        negative_description_mean_cosine=float((negative@negative.T)[upper].mean()),
        leave_one_pair_out_cosines=loo.tolist(),leave_one_pair_out_min=float(loo.min()),
        leave_one_pair_out_negative_fraction=float((loo<0).mean()),
        leave_wording_out_cosines=families,minimum_wording_holdout_cosine=min((v for v in families if v is not None),default=None),
        degenerate_wording_holdouts=sum(v is None for v in families),
        leave_context_out_cosines=contexts,minimum_context_holdout_cosine=min((v for v in contexts if v is not None),default=None),
        worst_pairs=[dict(index=int(i),agreement_with_other_pairs=float(loo[i]),**pairs[i]) for i in worst])
    uf,fi=np.unique(f,return_inverse=True);uc,ci=np.unique(c,return_inverse=True)
    balanced=len(set(zip(f,c)))==k==len(uf)*len(uc)
    if balanced:
        fw=weights(len(uf),draws,734);cw=weights(len(uc),draws,735)
        result['context_resampling']=angular_spread(raw_gram,cw[:,ci]/len(uf))
        result['crossed_resampling']=angular_spread(raw_gram,fw[:,fi]*cw[:,ci])
        result['resampling_design']='Independently resample 8 scenes and 3 wording families, preserving their crossed cells; radius is bank-resampling dispersion, not a calibrated population confidence cone.'
    else:
        result['pair_resampling']=angular_spread(raw_gram,weights(k,draws))
        result['resampling_design']='Original bank: 8 pairs, with wording/context confounded. Pair-resampling dispersion only; cannot separate scene and wording uncertainty.'
    return result,gram


def main():
    p=argparse.ArgumentParser();p.add_argument('--run',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True);p.add_argument('--draws',type=int,default=2500)
    a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    read=lambda n:json.loads((a.run/n).read_text())
    d=np.load(a.run/'image-scores.npz');rows=[json.loads(l) for l in (a.run/'validation-rows.jsonl').read_text().splitlines()]
    names=read('associations.json')['concepts'];heads=read('checkpoints.json')
    ids=d['prompt_ids'];labels=d['labels'];train=np.array([r['explanation_fit'] for r in rows]);held=~train
    assert not set(ids[train])&set(ids[held])
    x=d['semantic'][:,0]-d['semantic'][:,1];random=d['random_scores'][:,0]-d['random_scores'][:,1]
    y=d['scores'][:,:,0]-d['scores'][:,:,1];native=d['native'][:,0]-d['native'][:,1]
    margins=np.column_stack([native,y]);correct=np.where(margins==0,.5,(margins>0)==labels[:,None])
    pair,prompt,acc_boot=cluster_accuracy(correct,ids,a.draws)
    report=dict(draws=a.draws,confidence_level=.95,seed=733,concepts=names,
        scope='95% percentile intervals resample whole prompt clusters. Checkpoints, concept bank and explanatory fits are fixed. No training-seed or checkpoint-selection uncertainty. R² intervals resample 442 evaluation prompts; accuracy uses 1,472 validation prompts; geometry uses 64 prompts. Correlation max-standardized bands cover 40 concepts within each head approximately, not all heads or prior selection.',
        accuracy=dict(order=['native']+[h['name'] for h in heads],pair_weighted=pair,prompt_balanced=prompt),models={})
    geom=np.load(a.run/'geometry.npz'); gw=weights(len(set(geom['prompt_ids'])),a.draws)
    for i,h in enumerate(heads):
        preds=[]
        for design in [native[:,None],np.column_stack([native,x]),np.column_stack([native,random])]:
            pred,_=ridge_predict(design,y[:,i],train,ids);preds.append(pred)
        moments=grouped(np.column_stack([y[held,i],y[held,i]**2]+[(y[held,i]-p[held])**2 for p in preds]),ids[held])
        def r2(m):return 1-m[...,2:]/(m[...,1]-m[...,0]**2)[...,None]
        point=r2(moments.mean(0));boot=r2(weights(len(moments),a.draws)@moments)
        learned=y[:,i]-h['native_weight']*native
        metrics=dict(r2_order=['native_only','native_plus_concepts','native_plus_random_seed329'],r2=bounds(point,boot),
            r2_concept_gain_over_native=bounds(point[1]-point[0],boot[:,1]-boot[:,0]),
            r2_concept_gain_over_random=bounds(point[1]-point[2],boot[:,1]-boot[:,2]),
            pair_accuracy_gain_over_native=bounds(correct[:,i+1].mean()-correct[:,0].mean(),acc_boot[:,i+1]-acc_boot[:,0]),
            heldout_learned_correlation=correlation_bounds(x[held],learned[held],ids[held],a.draws),geometry={})
        for name,index in [('full',i),('learned',i+3)]:
            values=grouped(geom['projections'][:,index]**2,geom['prompt_ids'])
            metrics['geometry'][name]=bounds(values.mean(0),gw@values)
        report['models'][h['name']]=metrics
    report['regularized_minus_scratch_pair_accuracy']=bounds(correct[:,3].mean()-correct[:,2].mean(),acc_boot[:,3]-acc_boot[:,2])
    (a.out/'confidence-bounds.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    print('Data uncertainty complete',flush=True)
    bank=read('concept-bank.json');agreement={};grams={}
    for encoder in ['siglip','pickscore']:
        t=np.load(a.run/(encoder+'-text.npz'));results=[];matrices=[]
        for i,concept in enumerate(bank['concepts']):
            r,g=direction_agreement(t['positive'][i],t['negative'][i],concept['pairs'],a.draws)
            results.append(dict(concept=concept['name'],**r));matrices.append(g)
        agreement[encoder]=results;grams[encoder]=np.stack(matrices)
        print(encoder,'direction agreement complete',flush=True)
    pilot=Path(__file__).resolve().parents[1]/'output/preference/semantic-cloud-pilot/semantic-pilot-jHL2IxIt/control/inputs.npz'
    if pilot.exists():
        original=json.loads(Path(__file__).with_name('semantic_concepts.json').read_text());t=np.load(pilot)
        assert t['concept_names'].tolist()==[c['name'] for c in original['concepts']]
        agreement['original_pilot_pickscore']=[]
        for i,c in enumerate(original['concepts']):
            r,_=direction_agreement(t['positive'][i],t['negative'][i],c['pairs'],a.draws)
            agreement['original_pilot_pickscore'].append(dict(concept=c['name'],**r))
    (a.out/'direction-agreement.json').write_text(json.dumps(dict(draws=a.draws,
        method='Cosines compare normalized positive-minus-negative directions, not the descriptions themselves. The experiment axis remains the normalized mean of RAW differences. Pairwise 5th–95th ranges describe scatter, not confidence intervals. Angular radii describe resampling sensitivity of the authored bank; only three wording families, with no claim of population coverage.',encoders=agreement),indent=2,allow_nan=False)+'\n')
    np.savez_compressed(a.out/'direction-gram-matrices.npz',**grams)


if __name__=='__main__':main()
