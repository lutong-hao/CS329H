"""Prompt-bootstrap intervals for concept alignment, refitting both bases."""
from pathlib import Path
import argparse,json,time
import numpy as np
from scipy.linalg import eigh
from semantic_statistics import unit
from analyze_pickscore_subspace import reward_gradient,mapped_basis


def eig_basis(cov,k=64):
    _,u=eigh(cov,subset_by_index=[len(cov)-k,len(cov)-1],driver='evr',check_finite=False)
    return u[:,::-1]


def main():
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);p.add_argument('--draws',type=int,default=200);a=p.parse_args()
    root=Path(__file__).resolve().parents[1];src=root/'output/preference/semantic-expanded';run=src/'run/full'
    c=np.load(src/'pickscore/subspace/pooled-inputs.npz');s=np.load(src/'pickscore/teacher-scores.npz');text=np.load(run/'pickscore-text.npz')
    rows=[json.loads(l) for l in (run/'validation-rows.jsonl').read_text().splitlines()]
    ids=s['prompt_ids'];fit=np.array([r['explanation_fit'] for r in rows]);_,first=np.unique(ids,return_index=True)
    first=first[np.argsort(ids[first])];first=first[fit[first]];anchors=s['image_indices'][first].reshape(-1)
    v=c['pooled'][anchors].astype(float);w=c['visual_projection'].astype(float)
    te=text['prompt_embeddings'];lookup={t:i for i,t in enumerate(text['prompt_ids'])}
    t=np.repeat(np.stack([te[lookup[p]] for p in ids[first]]).astype(float),2,axis=0)
    g=reward_gradient(v,w,t,float(text['logit_scale']))
    axes=unit((unit(text['positive'])-unit(text['negative'])).mean(1))
    previous=json.loads((a.out/'interpretability_analysis.json').read_text())
    # Center once for numerical accuracy; each bootstrap draw is recentered again.
    x=v-v.mean(0);rng=np.random.default_rng(202612052);draws=[];start=time.monotonic()
    for i in range(a.draws):
        count=rng.multinomial(len(first),np.full(len(first),1/len(first)))
        weight=np.repeat(count,2)/len(v);mu=weight@x
        h=g.T@(g*weight[:,None]);cov=x.T@(x*weight[:,None])-np.outer(mu,mu)
        ug=eig_basis(h);up=eig_basis(cov)
        qg=mapped_basis(w,ug);qp=mapped_basis(w,up)
        ag=np.sum((axes@qg)**2,axis=1);ap=np.sum((axes@qp)**2,axis=1)
        draws.append(np.stack([ag,ap,ag-ap]))
        if (i+1)%20==0:print('BOOTSTRAP',i+1,'/',a.draws,'seconds',round(time.monotonic()-start,1),flush=True)
    draws=np.array(draws);h=np.array(previous['alignment']['64']['h']);pca=np.array(previous['alignment']['64']['pca'])
    report=dict(status='completed',draws=a.draws,rank=64,fit_prompts=len(first),concepts=previous['concepts'],
        protocol='Central 95% prompt-bootstrap refit ranges: resample 1030 fitting prompts with replacement, keep both images, refit raw-gradient and centered-PCA bases in each draw, then map through W and measure squared unit-concept projection norms.',
        limitations='Conditional on encoder checkpoint, authored text contrasts and chosen rank. Substantial refit bias appears for some probes, so ranges are explicitly descriptive refit uncertainty, not calibrated population confidence intervals. They need not contain the original full-fit estimate.',
        gradient=dict(estimate=h.tolist(),refit_range95=np.quantile(draws[:,0],[.025,.975],axis=0).T.tolist(),bootstrap_mean=draws[:,0].mean(0).tolist()),
        pca=dict(estimate=pca.tolist(),refit_range95=np.quantile(draws[:,1],[.025,.975],axis=0).T.tolist(),bootstrap_mean=draws[:,1].mean(0).tolist()),
        gradient_minus_pca=dict(estimate=(h-pca).tolist(),refit_range95=np.quantile(draws[:,2],[.025,.975],axis=0).T.tolist(),bootstrap_mean=draws[:,2].mean(0).tolist()),
        random=dict(estimate=previous['alignment']['64']['transported_random_mean'],
            seed_range95=previous['alignment']['64']['transported_random_q025_q975'],
            note='Central 95% range over 20 random pooled bases transported through W, not a data confidence interval.'),
        elapsed_seconds=time.monotonic()-start)
    a.out.mkdir(parents=True,exist_ok=True)
    (a.out/'concept_alignment_bootstrap.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    np.savez_compressed(a.out/'concept_alignment_bootstrap_draws.npz',draws=draws)
    print('COMPLETE',a.out/'concept_alignment_bootstrap.json',flush=True)


if __name__=='__main__':main()
