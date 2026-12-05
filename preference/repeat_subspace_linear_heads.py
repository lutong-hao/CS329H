"""Repeated nested prompt CV for dimension-matched linear preference models.

Three independent five-fold partitions. Each outer training fold has three
inner folds, including refitting every data-dependent basis and RMS scale.
Never use an outer evaluation label to fit, scale, or select its model.
Warm starts only accelerate the same convex L2-logistic objective.
"""
from pathlib import Path
import argparse, concurrent.futures, hashlib, json, time, multiprocessing, traceback, sys
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from semantic_statistics import grouped
from train_subspace_linear_heads import prompt_weights, top_basis
from analyze_pickscore_subspace import reward_gradient

RANKS=[1,2,4,8,12,16,24,32,48,64,96,128,192,256,384,512]
ALPHAS=10.**np.arange(1,-4.01,-.5)
NAMES=['gradient','pca','prompt_only','random']
DATA=None

def initialize():
    global DATA
    if sys.platform.startswith('linux'):
        import resource
        resource.setrlimit(resource.RLIMIT_AS,(4*1024**3,4*1024**3))
    print('INITIALIZE',multiprocessing.current_process().name,flush=True)
    root=Path(__file__).resolve().parents[1]
    src=root/'output/preference/semantic-expanded';run=src/'run/full'
    c=np.load(src/'pickscore/subspace/pooled-inputs.npz')
    s=np.load(src/'pickscore/teacher-scores.npz');tx=np.load(run/'pickscore-text.npz')
    raw_ids=s['prompt_ids']
    grouping=json.loads((run/'cv-prompt-groups.json').read_text())
    np.testing.assert_array_equal(s['pair_ids'],grouping['pair_ids'])
    ids=np.array(grouping['prompt_keys']);unique,group=np.unique(ids,return_inverse=True)
    _,first=np.unique(ids,return_index=True)
    v=c['pooled'].astype(float);w=c['visual_projection'].astype(float)
    np.testing.assert_array_equal(c['image_keys'],s['image_keys'])
    lookup={p:i for i,p in enumerate(tx['prompt_ids'])}
    # NPZ access decompresses the entire array. Cache it once, before indexing;
    # per-row NPZ reads would retain thousands of full backing arrays via views.
    prompt_embeddings=tx['prompt_embeddings']
    t=np.stack([prompt_embeddings[lookup[p]] for p in raw_ids]).astype(float)
    indices=s['image_indices'];anchors=indices[first].reshape(-1)
    norm=np.linalg.norm(v@w.T,axis=1);vn=v/norm[:,None]
    delta=vn[indices[:,0]]-vn[indices[:,1]];prompt=t@w
    teacher=float(tx['logit_scale'])*np.sum(delta*prompt,axis=1)
    np.testing.assert_allclose(teacher,s['scores'][:,0]-s['scores'][:,1],atol=2e-5)
    g=reward_gradient(v[anchors],w,np.repeat(t[first],2,axis=0),float(tx['logit_scale']))
    DATA=dict(ids=ids,unique=unique,group=group,first=first,x=v[anchors],g=g,
        prompt=prompt,delta=delta,labels=s['labels'].astype(float),teacher=teacher,
        indices=indices,pair_ids=s['pair_ids'])
    print('DATA READY',multiprocessing.current_process().name,'prompts',len(unique),flush=True)

def partition(n,folds,seed):
    order=np.random.default_rng(seed).permutation(n)
    result=np.empty(n,dtype=np.int16)
    for k,idx in enumerate(np.array_split(order,folds)):result[idx]=k
    return result

def bases(mask,random):
    d=DATA;af=np.repeat(mask[d['first']],2);x=d['x'][af]
    return dict(gradient=top_basis(d['g'][af],512),
        pca=top_basis(x-x.mean(0),512),
        prompt_only=top_basis(d['prompt'][d['first']][mask[d['first']]],512),random=random)

def feature_parts(u):
    if u is None:return DATA['delta'],DATA['prompt']
    return DATA['delta']@u,DATA['prompt']@u

def features(parts,k):
    a,b=parts;return np.column_stack([a[:,:k],a[:,:k]*b[:,:k]])

def path(x,y,ids,alphas):
    weight=prompt_weights(ids);scale=np.maximum(np.sqrt(weight@(x*x)),1e-10)
    xx=np.ascontiguousarray(x/scale);coefs=[];diagnostics=[];coef=np.zeros(xx.shape[1])
    for alpha in alphas:
        def fun(beta):
            m=xx@beta
            return (weight@(np.logaddexp(0,m)-y*m)+alpha*(beta@beta)/2,
                    xx.T@(weight*(expit(m)-y))+alpha*beta)
        result=minimize(fun,coef,jac=True,method='L-BFGS-B',
            options=dict(maxiter=4000,ftol=1e-10,gtol=5e-6,maxls=40))
        _,grad=fun(result.x);error=float(np.max(abs(grad)))
        assert result.success and error<2e-4,(result.message,error,len(coef),alpha)
        coef=result.x
        coefs.append(coef/scale)
        diagnostics.append(dict(iterations=int(result.nit),gradient_max=error))
    return np.stack(coefs),diagnostics

def run_fold(task):
    out,repeat,fold=task;out=Path(out);dest=out/f'repeat-{repeat}-fold-{fold}'
    if dest.with_suffix('.json').exists() and dest.with_suffix('.npz').exists():
        existing=json.loads(dest.with_suffix('.json').read_text())
        assert existing['ranks']==RANKS and existing['alphas']==ALPHAS.tolist()
        return existing
    start=time.monotonic();d=DATA;n=len(d['unique'])
    outer=partition(n,5,202612060+repeat);test_prompt=outer==fold
    train_prompt=~test_prompt;test=test_prompt[d['group']];train=~test
    assert not set(d['ids'][test])&set(d['ids'][train])
    # The available archive has no images shared across different prompt groups.
    shared=len(set(d['indices'][test].reshape(-1))&set(d['indices'][train].reshape(-1)))
    assert shared==0
    inner=np.full(n,-1,dtype=np.int16)
    inner[train_prompt]=partition(train_prompt.sum(),3,202612070+repeat*5+fold)
    qb,_=np.linalg.qr(np.random.default_rng(329+repeat*5+fold).normal(size=(1280,512)),mode='reduced')
    losses={name:np.zeros((1 if name=='uncompressed' else len(RANKS),len(ALPHAS))) for name in NAMES+['uncompressed']}
    for j in range(3):
        fit=train&(inner[d['group']]!=j);dev=train&(inner[d['group']]==j)
        bb=bases(fit,qb)
        assert not set(d['ids'][fit])&set(d['ids'][dev])
        for name in NAMES+['uncompressed']:
            pp=feature_parts(None if name=='uncompressed' else bb[name])
            for ki,k in enumerate([1280] if name=='uncompressed' else RANKS):
                x=features(pp,k)
                coef,_=path(x[fit],d['labels'][fit],d['ids'][fit],ALPHAS)
                pred=x[dev]@coef.T
                # Sum equally weighted per-prompt losses across the three dev folds.
                per_prompt=grouped(np.logaddexp(0,pred)-d['labels'][dev,None]*pred,d['ids'][dev])
                losses[name][ki]+=per_prompt.sum(0)/train_prompt.sum()
            print('INNER MODEL',repeat,fold,j,name,'seconds',round(time.monotonic()-start,1),flush=True)
        print('INNER',repeat,fold,j,'seconds',round(time.monotonic()-start,1),flush=True)
    bb=bases(train,qb);predictions={};models={}
    for name in NAMES+['uncompressed']:
        pp=feature_parts(None if name=='uncompressed' else bb[name]);mm=[];rr=[]
        for ki,k in enumerate([1280] if name=='uncompressed' else RANKS):
            x=features(pp,k);best=int(np.argmin(losses[name][ki]));alpha=ALPHAS[best]
            coef,diag=path(x[train],d['labels'][train],d['ids'][train],[alpha])
            pred=x[test]@coef[0];mm.append(pred)
            rr.append(dict(rank=k,parameters=2*k,alpha=float(alpha),
                inner_log_losses=losses[name][ki].tolist(),optimization=diag[0]))
            # Pair-order reversal must give complementary preference probabilities.
            np.testing.assert_allclose(expit(pred)+expit(-x[test]@coef[0]),1.,atol=1e-12)
        predictions[name]=np.stack(mm);models[name]=rr
    majority=1 if prompt_weights(d['ids'][train])@d['labels'][train]>=.5 else 0
    result=dict(status='completed',repeat=repeat,fold=fold,ranks=RANKS,alphas=ALPHAS.tolist(),
        train_prompts=int(train_prompt.sum()),test_prompts=int(test_prompt.sum()),
        train_pairs=int(train.sum()),test_pairs=int(test.sum()),shared_images=shared,
        random_seed=329+repeat*5+fold,majority_side=int(majority),models=models,
        elapsed_seconds=time.monotonic()-start)
    np.savez_compressed(dest.with_suffix('.npz'),test_indices=np.flatnonzero(test),
        outer_prompt_folds=outer,inner_prompt_folds=inner,**predictions)
    dest.with_suffix('.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print('OUTER COMPLETE',repeat,fold,'seconds',round(result['elapsed_seconds'],1),flush=True)
    return result

def checked_fold(task):
    try:return run_fold(task)
    except BaseException:
        print('FOLD FAILED',task[1:],flush=True)
        traceback.print_exc()
        raise

def summarize(out,repeats):
    initialize();d=DATA;n=len(d['ids']);ng=len(d['unique'])
    values={name:np.full((repeats,ng,len(RANKS),2),np.nan) for name in NAMES}
    values.update({name:np.full((repeats,ng,1,2),np.nan) for name in ['uncompressed','teacher','fixed_side']})
    folds=[]
    for r in range(repeats):
        margins={name:np.full((n,1 if name=='uncompressed' else len(RANKS)),np.nan) for name in NAMES+['uncompressed']}
        majority=np.full(n,np.nan);seen=np.zeros(n,int)
        for f in range(5):
            dest=out/f'repeat-{r}-fold-{f}';a=np.load(dest.with_suffix('.npz'))
            record=json.loads(dest.with_suffix('.json').read_text());folds.append(record)
            test=a['test_indices'];seen[test]+=1;majority[test]=record['majority_side']
            for name in margins:margins[name][test]=a[name].T
        assert (seen==1).all()
        margins['teacher']=d['teacher'][:,None]
        for name,m in margins.items():
            assert np.isfinite(m).all()
            accuracy=np.where(m==0,.5,(m>0)==d['labels'][:,None])
            logloss=np.logaddexp(0,m)-d['labels'][:,None]*m
            values[name][r]=grouped(np.stack([accuracy,logloss],axis=-1),d['ids'])
        values['fixed_side'][r,:,0,0]=grouped((majority==d['labels'])[:,None],d['ids'])[:,0]
        values['fixed_side'][r,:,0,1]=np.log(2) # Not a probabilistic side-model log loss; excluded below.
    boot=np.random.default_rng(202612081).multinomial(ng,np.full(ng,1/ng),size=2500)/ng
    report=dict(status='completed',repeats=repeats,outer_folds=5,inner_folds=3,ranks=RANKS,
        alphas=ALPHAS.tolist(),prompts=ng,pairs=n,final_head_fits=len(folds)*(4*len(RANKS)+1),
        protocol='Three repetitions of five-fold normalized-prompt-disjoint evaluation (1471 caption groups, merging one duplicate among 1472 raw prompt strings); three-fold inner selection by equal-prompt log loss; data-dependent bases and RMS scales refitted in every inner fold. Results average metrics, never predictions, over repetitions.',
        intervals='2500 paired prompt-bootstrap draws on repetition-averaged out-of-fold metrics. Conditional on the computed fits and partitions; excludes full training-population uncertainty. Simultaneous bands use bootstrap maximum standardized deviation over 16 ranks and both metrics.',
        limitations=['Reused validation archive, not a newly collected independent test. Possible encoder pretraining overlap.',
          'Overlapping training folds and repeated evaluations are not independent datasets. Repetitions reduce partition noise without increasing the number of observed prompts.',
          'Features keep the original image projection norm. No encoder or image generator is retrained.',
          'Prompt-derived basis uses text only to fit directions, but the prediction head sees both candidate images.',
          'One independent random basis per outer fold (15 bases), rather than an ensemble of their predictions.',
          'Canonical uncompressed interaction head is a reference, not an accuracy upper bound. All comparisons use the same 2k-coefficient feature form.'],
        models={},paired_gradient_minus_pca={},fold_summary=[])
    for name,v in values.items():
        av=v.mean(0);point=av.mean(0);draw=np.einsum('bn,nkm->bkm',boot,av)
        repeat=v.mean(1)
        report['models'][name]={}
        for ki,k in enumerate([1280] if name in ['uncompressed','teacher','fixed_side'] else RANKS):
            report['models'][name][str(k)]={m:dict(estimate=float(point[ki,mi]),
                ci95=np.quantile(draw[:,ki,mi],[.025,.975]).tolist(),
                repeat_estimates=repeat[:,ki,mi].tolist())
                for mi,m in enumerate(['accuracy','log_loss']) if name!='fixed_side' or mi==0}
    # Positive accuracy difference favors gradients; negative log-loss difference does.
    difference=(values['gradient']-values['pca']).mean(0)
    point=difference.mean(0);draw=np.einsum('bn,nkm->bkm',boot,difference)
    se=draw.std(0,ddof=1);critical=np.quantile(np.max(abs((draw-point)/se).reshape(len(draw),-1),axis=1),.95)
    for ki,k in enumerate(RANKS):
        report['paired_gradient_minus_pca'][str(k)]={m:dict(estimate=float(point[ki,mi]),
            ci95=np.quantile(draw[:,ki,mi],[.025,.975]).tolist(),
            simultaneous95=[float(point[ki,mi]-critical*se[ki,mi]),float(point[ki,mi]+critical*se[ki,mi])],
            repeat_estimates=(values['gradient']-values['pca']).mean(1)[:,ki,mi].tolist())
            for mi,m in enumerate(['accuracy','log_loss'])}
    report['simultaneous_critical_value']=float(critical)
    # Descriptive summary of a fixed low-rank range, with equal weight per log-grid point.
    low=[RANKS.index(k) for k in [1,2,4,8,16,32]]
    mean_difference=difference[:,low].mean(1);b=boot@mean_difference
    report['low_rank_mean_difference']={m:dict(estimate=float(mean_difference[:,mi].mean()),
        ci95=np.quantile(b[:,mi],[.025,.975]).tolist(),ranks=[1,2,4,8,16,32]) for mi,m in enumerate(['accuracy','log_loss'])}
    for f in folds:
        report['fold_summary'].append({k:f[k] for k in ['repeat','fold','train_prompts','test_prompts','train_pairs','test_pairs','shared_images','elapsed_seconds']})
    (out.parent/'linear_heads_repeated.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    np.savez_compressed(out.parent/'linear_heads_repeated_prompt_metrics.npz',**values,prompt_ids=d['unique'])
    print('SUMMARY',out.parent/'linear_heads_repeated.json',flush=True)

def main():
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True)
    p.add_argument('--workers',type=int,default=3);p.add_argument('--repeats',type=int,default=3)
    p.add_argument('--summarize-only',action='store_true');a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=True)
    if not a.summarize_only:
        tasks=[(str(a.out),r,f) for r in range(a.repeats) for f in range(5)]
        print('BEGIN REPEATED CV',len(tasks),'outer folds;',a.workers,'spawned workers',flush=True)
        with concurrent.futures.ProcessPoolExecutor(max_workers=a.workers,initializer=initialize,
                mp_context=multiprocessing.get_context('spawn')) as pool:
            try:
                for future in concurrent.futures.as_completed([pool.submit(checked_fold,t) for t in tasks]):
                    result=future.result()
                    print('SAVED',result['repeat'],result['fold'],flush=True)
            except BaseException:
                for child in multiprocessing.active_children():child.terminate()
                raise
    summarize(a.out,a.repeats)

if __name__=='__main__':main()
