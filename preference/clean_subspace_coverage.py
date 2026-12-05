"""Re-evaluate archived basis protocol after excluding one duplicate held caption."""
from pathlib import Path
import argparse,json
import numpy as np
from train_subspace_linear_heads import top_basis
from analyze_pickscore_subspace import reward_gradient

def main():
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    root=Path(__file__).resolve().parents[1];src=root/'output/preference/semantic-expanded'
    cache=np.load(src/'pickscore/subspace/pooled-inputs.npz');s=np.load(src/'pickscore/teacher-scores.npz')
    tx=np.load(src/'run/full/pickscore-text.npz');mapping=json.loads((src/'run/full/cv-prompt-groups.json').read_text())
    np.testing.assert_array_equal(s['pair_ids'],mapping['pair_ids'])
    ids=s['prompt_ids'];keys=np.array(mapping['prompt_keys']);fit=np.array(mapping['original_fit'])
    fitting_keys=set(keys[fit]);held=(~fit)&np.array([k not in fitting_keys for k in keys])
    _,first=np.unique(ids,return_index=True);af=np.repeat(fit[first],2);eh=np.repeat(held[first],2)
    assert fit[first].sum()==1030 and held[first].sum()==441
    assert not set(keys[fit])&set(keys[held])
    anchors=s['image_indices'][first].reshape(-1)
    v=cache['pooled'].astype(float);w=cache['visual_projection'].astype(float)
    text=tx['prompt_embeddings'];lookup={p:i for i,p in enumerate(tx['prompt_ids'])}
    t=np.stack([text[lookup[i]] for i in ids]).astype(float)
    g=reward_gradient(v[anchors],w,np.repeat(t[first],2,axis=0),float(tx['logit_scale']))
    xf=v[anchors[af]];prompt=t@w
    bases=dict(gradient=top_basis(g[af],256),pca=top_basis(xf-xf.mean(0),256),
        prompt_only=top_basis(prompt[first][fit[first]],256))
    eg=g[eh];x=v[anchors[eh]];xc=x-x.mean(0)
    total=np.sum(eg*eg,axis=1).reshape(441,2).mean(1)
    boot=np.random.default_rng(202612092).multinomial(441,np.full(441,1/441),size=2500)/441
    report=dict(status='completed',fit_prompts=1030,evaluation_prompts=441,
        fit_images=2060,evaluation_images=882,removed_held_raw_prompts=1,
        protocol='Preserve original 1030-prompt fitting set and first-pair anchors; exclude the one held raw caption whose normalized prompt_key occurs in fitting data. No evaluation fitting or label selection.',
        intervals='2500 held-prompt bootstrap ratio intervals conditional on fixed bases.',bases={})
    for name,u in bases.items():
        energy=np.cumsum((eg@u)**2,axis=1).reshape(441,2,256).mean(1)
        point=energy.mean(0)/total.mean();draw=(boot@energy)/(boot@total)[:,None]
        variance=np.sum((xc@u[:,:64])**2)/np.sum(xc*xc)
        report['bases'][name]=dict(coverage_curve=point.tolist(),ci95=np.quantile(draw,[.025,.975],axis=0).T.tolist(),feature_variance64=float(variance))
    paired=eg.reshape(441,2,1280);mu=paired.mean(1)
    report['prompt_mean_trace_fraction']=float(np.sum(mu*mu,axis=1).mean()/total.mean())
    a.out.mkdir(parents=True,exist_ok=True)
    (a.out/'coverage_prompt_clean.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    print('CLEAN COVERAGE COMPLETE', {n:round(r['coverage_curve'][63]*100,3) for n,r in report['bases'].items()},flush=True)

if __name__=='__main__':main()
