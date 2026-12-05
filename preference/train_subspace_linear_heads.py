"""Prompt-conditioned linear Bradley--Terry heads on frozen projected features.

Basis fitting and feature scaling never use outer evaluation prompts. An inner
prompt split selects L2 strength; each basis and head are then refitted on all
outer fitting prompts. The encoder and PickScore weights remain frozen.
"""
from pathlib import Path
import argparse,json,time
import numpy as np
from scipy.linalg import eigh
from scipy.optimize import minimize
from scipy.special import expit
from semantic_statistics import grouped,unit
from analyze_pickscore_subspace import reward_gradient


def top_basis(x,k):
    cov=x.T@x/len(x)
    vals,vecs=eigh(cov,subset_by_index=[cov.shape[0]-k,cov.shape[0]-1],driver='evr',check_finite=False)
    assert vals[0]>max(vals[-1],1e-30)*1e-11,'Requested rank exceeds resolved sample rank'
    return vecs[:,::-1]


def prompt_weights(ids):
    _,inv,counts=np.unique(ids,return_inverse=True,return_counts=True)
    w=1/counts[inv];return w/w.sum()


def fit_head(x,y,ids,alpha):
    weights=prompt_weights(ids)
    scale=np.sqrt(weights@(x*x));scale=np.maximum(scale,1e-10)
    xx=np.ascontiguousarray(x/scale)
    def objective(coef):
        m=xx@coef
        loss=weights@(np.logaddexp(0,m)-y*m)+alpha*(coef@coef)/2
        grad=xx.T@(weights*(expit(m)-y))+alpha*coef
        return loss,grad
    result=minimize(objective,np.zeros(xx.shape[1]),jac=True,method='L-BFGS-B',
        options=dict(maxiter=4000,ftol=1e-11,gtol=5e-6,maxls=40))
    _,gradient=objective(result.x)
    assert result.success and np.max(abs(gradient))<2e-4,(result.message,np.max(abs(gradient)))
    return result.x/scale,dict(iterations=int(result.nit),gradient_max=float(np.max(abs(gradient))))


def main():
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);args=p.parse_args()
    out=args.out;out.mkdir(parents=True,exist_ok=True);root=Path(__file__).resolve().parents[1]
    src=root/'output/preference/semantic-expanded';run=src/'run/full';teacher=src/'pickscore'
    c=np.load(teacher/'subspace/pooled-inputs.npz');s=np.load(teacher/'teacher-scores.npz');text=np.load(run/'pickscore-text.npz')
    rows=[json.loads(l) for l in (run/'validation-rows.jsonl').read_text().splitlines()]
    ids=s['prompt_ids'];outer_fit=np.array([r['explanation_fit'] for r in rows]);held=~outer_fit
    np.testing.assert_array_equal(s['pair_ids'],[r['pair_id'] for r in rows])
    fit_ids=np.unique(ids[outer_fit]);order=np.random.default_rng(202612051).permutation(len(fit_ids))
    dev_ids=set(fit_ids[order[:206]]);dev=np.array([v in dev_ids for v in ids]);train=outer_fit&~dev
    assert len(set(ids[train]))==824 and len(set(ids[dev]))==206 and len(set(ids[held]))==442
    assert not set(ids[outer_fit])&set(ids[held])
    _,first=np.unique(ids,return_index=True);first=first[np.argsort(ids[first])]
    indices=s['image_indices'];anchors=indices[first].reshape(-1)
    v=c['pooled'].astype(float);w=c['visual_projection'].astype(float);te=text['prompt_embeddings']
    lookup={p:i for i,p in enumerate(text['prompt_ids'])};t=np.stack([te[lookup[p]] for p in ids]).astype(float)
    tau=float(text['logit_scale']);norm=np.linalg.norm(v@w.T,axis=1);vnorm=v/norm[:,None]
    prompt_pooled=t@w;delta=vnorm[indices[:,0]]-vnorm[indices[:,1]]
    full=tau*np.sum(delta*prompt_pooled,axis=1);labels=s['labels'].astype(float)
    np.testing.assert_allclose(full,s['scores'][:,0]-s['scores'][:,1],atol=2e-5)
    g=reward_gradient(v[anchors],w,np.repeat(t[first],2,axis=0),tau)
    ranks=[1,2,4,8,16,32,64,128,256,512];alphas=[10.,1.,.1,.01,.001,.0001,.00001,.000001]
    all_bases={}
    for split,mask in [('inner',train),('outer',outer_fit)]:
        af=np.repeat(mask[first],2);xf=v[anchors[af]]
        all_bases[split]=dict(gradient=top_basis(g[af],512),pca=top_basis(xf-xf.mean(0),512),
            prompt_only=top_basis(prompt_pooled[first][mask[first]],512))
        for seed in range(329,334):
            qb,_=np.linalg.qr(np.random.default_rng(seed).normal(size=(1280,512)),mode='reduced')
            all_bases[split]['random_'+str(seed)]=qb
    boot=np.random.default_rng(20261205).multinomial(442,np.full(442,1/442),size=2500)/442
    def evaluate(m):
        prob=expit(m)
        values=grouped(np.column_stack([np.where(m==0,.5,(m>0)==labels),
            np.logaddexp(0,m)-labels*m,(prob-labels)**2,(np.sign(m)==np.sign(full))])[held],ids[held])
        point=values.mean(0);b=boot@values
        return {name:dict(estimate=float(point[j]),ci95=np.quantile(b[:,j],[.025,.975]).tolist())
            for j,name in enumerate(['accuracy','log_loss','brier','teacher_agreement'])},values
    teacher_metrics,teacher_prompt=evaluate(full)
    report=dict(status='running',ranks=ranks,alphas=alphas,fit_prompts=1030,inner_train_prompts=824,
        development_prompts=206,evaluation_prompts=442,fit_pairs=int(outer_fit.sum()),evaluation_pairs=int(held.sum()),
        feature_formula='a=U_k^T v/||Wv||, b=U_k^T W^T t; phi(v,c)=[a, a*b]; score=theta^T phi; 2k trainable weights, no intercept in pair margin.',
        normalization='Original ||Wv|| retained as a fixed scalar; this is a feature-information experiment, not encoder or end-to-end computational compression.',
        preprocessing='Pair-feature RMS fitted with equal prompt weights; no intercept or difference centering, so swapping A/B exactly negates the margin.',
        selection='Inner basis fit on 824 prompts; alpha minimizes equal-prompt development log loss on 206 prompts. Refit basis, scaling and head on all 1030 fitting prompts. Never select on 442 evaluation prompts.',
        intervals='2500 evaluation-prompt bootstrap draws conditional on selected alpha, fitted head/basis. Random is mean metric of five fixed seeds, not a prediction ensemble.',
        teacher=teacher_metrics,models={},random_seeds=list(range(329,334)),
        limitations=['Previously reused validation data; possible PickScore pretraining overlap.',
            'Directions ordered by eigenvalues; features project onto eigenvectors, never onto eigenvalues.',
            'Linear score in image and image-prompt product features; prompt-conditioned bilinear interaction is explicit.',
            'Different bases specify different diagonal interaction features; uncompressed reference is canonical pooled coordinates, not an accuracy upper bound.',
            'Intervals exclude head-training, hyperparameter-selection, basis-fitting and training-seed uncertainty.'])
    saved={};prompt_values={};start=time.monotonic()
    for name in list(all_bases['outer'])+['uncompressed']:
        results={};ranklist=[1280] if name=='uncompressed' else ranks
        ub_inner=np.eye(1280) if name=='uncompressed' else all_bases['inner'][name]
        ub_outer=np.eye(1280) if name=='uncompressed' else all_bases['outer'][name]
        inner_delta=delta@ub_inner;inner_prompt=prompt_pooled@ub_inner
        outer_delta=delta@ub_outer;outer_prompt=prompt_pooled@ub_outer
        for k in ranklist:
            inner=np.column_stack([inner_delta[:,:k],inner_delta[:,:k]*inner_prompt[:,:k]])
            losses=[]
            for alpha in alphas:
                coef,_=fit_head(inner[train],labels[train],ids[train],alpha)
                pred=inner[dev]@coef
                losses.append(float(prompt_weights(ids[dev])@(np.logaddexp(0,pred)-labels[dev]*pred)))
            selected=alphas[int(np.argmin(losses))]
            outer=np.column_stack([outer_delta[:,:k],outer_delta[:,:k]*outer_prompt[:,:k]])
            coef,diagnostics=fit_head(outer[outer_fit],labels[outer_fit],ids[outer_fit],selected)
            margin=outer@coef;metrics,values=evaluate(margin)
            change=values[:,0]-teacher_prompt[:,0]
            metrics['accuracy_minus_teacher']=dict(estimate=float(change.mean()),ci95=np.quantile(boot@change,[.025,.975]).tolist())
            results[str(k)]=dict(parameters=2*k,alpha=selected,development_log_losses=losses,metrics=metrics,optimization=diagnostics)
            saved[name+'_'+str(k)+'_coef']=coef;prompt_values[name,k]=values
            if name=='uncompressed':saved['uncompressed_margins']=margin
        report['models'][name]=results
        (out/'linear_heads.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
        print('TRAINED',name,'last rank',k,'accuracy',metrics['accuracy']['estimate'],'seconds',round(time.monotonic()-start,1),flush=True)
    report['random_mean']={}
    for k in ranks:
        vals=np.stack([prompt_values['random_'+str(seed),k] for seed in range(329,334)])
        av=vals.mean(0);point=av.mean(0);draw=boot@av
        report['random_mean'][str(k)]={n:dict(estimate=float(point[j]),ci95=np.quantile(draw[:,j],[.025,.975]).tolist())
            for j,n in enumerate(['accuracy','log_loss','brier','teacher_agreement'])}
        report['random_mean'][str(k)]['accuracy_seed_range']=np.quantile(vals[:,:,0].mean(1),[0,1]).tolist()
    report['paired_accuracy']={}
    for k in ranks:
        comp={}
        for name in ['pca','prompt_only','uncompressed','random_mean']:
            reference=prompt_values[name,1280 if name=='uncompressed' else k] if name!='random_mean' else np.mean([prompt_values['random_'+str(seed),k] for seed in range(329,334)],axis=0)
            change=prompt_values['gradient',k][:,0]-reference[:,0]
            comp[name]=dict(estimate=float(change.mean()),ci95=np.quantile(boot@change,[.025,.975]).tolist())
        report['paired_accuracy'][str(k)]=comp
    for name,u in all_bases['outer'].items():saved[name+'_basis']=u
    saved['inner_development_prompt_ids']=np.array(sorted(dev_ids))
    report['status']='completed';report['elapsed_seconds']=time.monotonic()-start
    (out/'linear_heads.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    np.savez_compressed(out/'linear_head_parameters.npz',**saved)
    print('COMPLETE',out/'linear_heads.json',flush=True)


if __name__=='__main__':main()
