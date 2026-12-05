"""Recompute key claims and supplementary matched-comparison statistics locally."""
import argparse
import json
from pathlib import Path
import numpy as np
from semantic_statistics import grouped, mean_interval, ridge_predict, weighted_correlation


def main():
    p = argparse.ArgumentParser(); p.add_argument('run', type=Path); a = p.parse_args()
    read = lambda name: json.loads((a.run/name).read_text())
    d = np.load(a.run/'image-scores.npz'); geom = np.load(a.run/'geometry.npz')
    rows = [json.loads(l) for l in (a.run/'validation-rows.jsonl').read_text().splitlines()]
    assoc = read('associations.json'); checkpoints = read('checkpoints.json'); proto = read('protocol.json')
    x = d['semantic'][:,0]-d['semantic'][:,1]; y = d['scores'][:,:,0]-d['scores'][:,:,1]
    native = d['native'][:,0]-d['native'][:,1]; ids = d['prompt_ids']; labels = d['labels']
    train = np.array([r['explanation_fit'] for r in rows]); held = ~train
    assert not (set(ids[train]) & set(ids[held]))
    assert x.shape == (6000,40) and y.shape == (6000,3)
    assert geom['projections'].shape == (128,7,40)
    for key in ['scores', 'semantic', 'native', 'random_scores']:
        assert np.isfinite(d[key]).all()
    checks = read('gradient-checks.json')
    assert checks[0]['gradient_decomposition_relative_error'] < 1e-5
    assert min(f['relative_error'] for f in checks[0]['finite_differences']) < .03
    assert geom['pool_cos'].min() > .999
    native_good = np.where(native==0,.5,(native>0)==labels)
    result = dict(status='passed', prompt_disjoint_explanation=True,
                  dimensions_verified=True, checkpoints=checkpoints,
                  numerical_checks=checks, minimum_pool_cosine=float(geom['pool_cos'].min()), models={})
    random = d['random_scores'][:,0]-d['random_scores'][:,1]
    for i, c in enumerate(checkpoints):
        name = c['name']; saved = assoc['models'][name]
        learned = y[:,i]-c['native_weight']*native
        r,_ = weighted_correlation(x[held],learned[held],ids[held],draws=10)
        np.testing.assert_allclose(r,saved['heldout_learned_correlation'],rtol=1e-10,atol=1e-10)
        np.testing.assert_allclose(geom['projections'][:,i],geom['projections'][:,i+3]+c['native_weight']*geom['projections'][:,6],rtol=1e-4,atol=1e-5)
        good = np.where(y[:,i]==0,.5,(y[:,i]>0)==labels)
        gap,ci = mean_interval((good-native_good)[:,None],ids)
        concept_pred,_ = ridge_predict(np.column_stack([native,x]),y[:,i],train,ids)
        random_pred,_ = ridge_predict(np.column_stack([native,random]),y[:,i],train,ids)
        delta = (y[held,i]-random_pred[held])**2-(y[held,i]-concept_pred[held])**2
        moments=grouped(np.column_stack([delta,y[held,i],y[held,i]**2]),ids[held])
        denom = moments[:,2].mean()-moments[:,1].mean()**2
        rng=np.random.default_rng(329); gains=[]
        for _ in range(500):
            z=moments[rng.integers(len(moments),size=len(moments))].mean(0)
            gains.append(z[0]/max(z[2]-z[1]**2,1e-12))
        local=read('local-geometry.json')['models'][name]
        np.testing.assert_allclose(local['sensitivity'],np.array(local['learned_sensitivity'])+local['native_sensitivity']+np.array(local['cross_term']),rtol=1e-4,atol=1e-6)
        result['models'][name]=dict(prompt_balanced_accuracy_gain_over_native=float(gap[0]),
            accuracy_gain_bootstrap_95=ci[0].tolist(),
            correct_when_native_wrong=int(((good==1)&(native_good==0)).sum()),
            wrong_when_native_correct=int(((good==0)&(native_good==1)).sum()),
            concept_r2_gain_over_random=float(moments[:,0].mean()/denom),
            concept_over_random_bootstrap_95=np.quantile(gains,[.025,.975]).tolist())
    result['standard_regularized_disagreement_pairs']=int(((y[:,1]>0)!=(y[:,2]>0)).sum())
    result['protocol']=proto
    if (a.run/'pickscore-control.json').exists():
        control=read('pickscore-control.json');t=np.load(a.run/'pickscore-text.npz')
        from semantic_statistics import unit
        axes=unit((unit(t['positive'])-unit(t['negative'])).mean(1))
        np.testing.assert_allclose(axes,t['axes'],rtol=1e-10,atol=1e-10)
        np.testing.assert_allclose(np.linalg.norm(t['prompt_embeddings'],axis=1),1,rtol=1e-6,atol=1e-6)
        assert len(set(t['prompt_ids'].tolist()))==4096
        sensitivity=np.mean((t['prompt_embeddings'].astype(float)*t['logit_scale']@axes.T)**2,axis=0)
        np.testing.assert_allclose(sensitivity,[c['sensitivity'] for c in control['concepts']],rtol=2e-6,atol=1e-6)
        assert control['images_evaluated']==0 and control['anchor_prompts']==4096
        result['pickscore_control']=dict(status='passed',unique_prompts=4096,images_evaluated=0,truncated_prompts=control['truncated_prompts'])
    (a.run/'verification-and-supplement.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k not in ['checkpoints','protocol']},indent=2))


if __name__ == '__main__':
    main()
