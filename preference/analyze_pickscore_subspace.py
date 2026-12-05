"""Frozen PickScore reward-H subspaces, mapped semantic readouts, and local probes.

H is estimated in post-LN pooled coordinates, never from evaluation prompts.
Language/image readouts use orth(W U_k) in the shared projected coordinates.
The local sensitivity calculation instead uses U_k itself, without transport.
"""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from semantic_statistics import unit, grouped, ridge_predict
from semantic_uncertainty import bounds, weights, correlation_bounds, angular_spread
from analyze_pickscore_pairs import regression, correctness
from compare_semantic_heads import correlation_draws


def reward_gradient(v, w, t, scale):
    q=v@w.T; norm=np.linalg.norm(q,axis=1,keepdims=True);z=q/norm
    return scale*((t-z*np.sum(z*t,axis=1,keepdims=True))/norm)@w


def top_basis(g, rank):
    h=g.T@g/len(g)
    vals,vecs=np.linalg.eigh(h);vals=vals[::-1];vecs=vecs[:,::-1]
    if vals[rank-1]<=max(vals[0],1e-30)*1e-12:
        raise ValueError('Requested subspace exceeds resolved gradient rank')
    return vals,vecs[:,:rank]


def mapped_basis(w,u):
    q,s,_=np.linalg.svd(w@u,full_matrices=False)
    if s[-1]<s[0]*1e-10:raise ValueError('Visual projection collapses subspace rank')
    return q


def wording_stats(delta, pairs):
    directions=unit(delta);cos=directions@directions.T
    family=np.array([p['wording_id'] for p in pairs]);context=np.array([p['context_id'] for p in pairs])
    upper=np.triu(np.ones(cos.shape,dtype=bool),1);same=family[:,None]==family[None,:]
    _,fi=np.unique(family,return_inverse=True);_,ci=np.unique(context,return_inverse=True)
    fw=weights(3,2500,734);cw=weights(8,2500,735)
    return dict(within_wording_mean_cosine=float(cos[upper&same].mean()),
                across_wording_mean_cosine=float(cos[upper&~same].mean()),
                negative_pairwise_fraction=float((cos[upper]<0).mean()),
                crossed_resampling=angular_spread(delta@delta.T,fw[:,fi]*cw[:,ci]))


def main():
    p=argparse.ArgumentParser();p.add_argument('--run',type=Path,required=True)
    p.add_argument('--teacher',type=Path,required=True);a=p.parse_args();out=a.teacher/'subspace'
    read=lambda path:json.loads(path.read_text())
    provenance=read(out/'inputs-provenance.json')
    assert hashlib.sha256((out/'pooled-inputs.npz').read_bytes()).hexdigest()==provenance['export_sha256']
    assert hashlib.sha256((a.teacher/'teacher-scores.npz').read_bytes()).hexdigest()==provenance['score_sha256']
    c=np.load(out/'pooled-inputs.npz');t=np.load(a.teacher/'teacher-scores.npz');d=np.load(a.run/'image-scores.npz');text=np.load(a.run/'pickscore-text.npz')
    rows=[json.loads(l) for l in (a.run/'validation-rows.jsonl').read_text().splitlines()]
    np.testing.assert_array_equal(c['image_keys'],t['image_keys']);np.testing.assert_array_equal(t['pair_ids'],[r['pair_id'] for r in rows])
    np.testing.assert_array_equal(t['prompt_ids'],d['prompt_ids']);np.testing.assert_array_equal(t['labels'],d['labels'])
    fit=np.array([r['explanation_fit'] for r in rows]);held=~fit;ids=t['prompt_ids'];labels=t['labels']
    assert not set(ids[fit])&set(ids[held])
    # First archived pair per prompt: exactly two observed images per prompt,
    # selected without rewards, labels, or concept values. All fit prompts used.
    _,first=np.unique(ids,return_index=True);first=first[np.argsort(ids[first])]
    anchors=t['image_indices'][first].reshape(-1);anchor_ids=np.repeat(ids[first],2)
    anchor_fit=np.repeat(fit[first],2);anchor_held=~anchor_fit
    prompt_lookup={s:i for i,s in enumerate(text['prompt_ids'])}
    prompt_embeddings=text['prompt_embeddings']
    txt=np.stack([prompt_embeddings[prompt_lookup[s]] for s in anchor_ids]).astype(float)
    v=c['pooled'].astype(float);w=c['visual_projection'].astype(float);scale=float(text['logit_scale'])
    q=v@w.T;n=np.linalg.norm(q,axis=1);z=q/n[:,None]
    np.testing.assert_allclose(z,t['embeddings'],atol=1e-6)
    g=reward_gradient(v[anchors],w,txt,scale)
    vals,u=top_basis(g[anchor_fit],128);np.testing.assert_allclose(u.T@u,np.eye(128),atol=1e-10)
    fit_trace=float(np.sum(g[anchor_fit]**2,axis=1).mean())
    checks=[]
    for i in [0,2,4]:
        vec=unit(g[i]);eps=.01;vv=v[anchors[i]]
        score=lambda x:scale*np.dot(unit(w@x),txt[i])
        fd=(score(vv+eps*vec)-score(vv-eps*vec))/(2*eps)
        checks.append(abs(fd-g[i]@vec)/max(abs(fd),1e-12))
    assert max(checks)<1e-4
    targets=np.column_stack([d['scores'][:,:,0]-d['scores'][:,:,1],t['scores'][:,0]-t['scores'][:,1]])
    native=d['native'][:,0]-d['native'][:,1];names=['Continuation','Scratch','Regularized','PickScore']
    correct=correctness(targets,labels);bank=read(a.run/'concept-bank.json');concepts=read(a.run/'associations.json')['concepts']
    delta=unit(text['positive'])-unit(text['negative']);axes=unit(delta.mean(1))
    image_delta=z[t['image_indices'][:,0]]-z[t['image_indices'][:,1]]
    eg=g[anchor_held];ez=z[anchors[anchor_held]];en=n[anchors[anchor_held]];eids=anchor_ids[anchor_held]
    tw=axes@w;zw=ez@w;coeff=ez@axes.T
    ds_norm2=(np.sum(tw*tw,axis=1)[None,:]-2*coeff*(zw@tw.T)+coeff**2*np.sum(zw*zw,axis=1)[:,None])/en[:,None]**2
    assert ds_norm2.min()>0
    full_deriv=(eg@tw.T-coeff*np.sum(eg*zw,axis=1)[:,None])/en[:,None]/np.sqrt(ds_norm2)
    bw=weights(len(set(eids)));energy_total=grouped(np.sum(eg*eg,axis=1)[:,None],eids)[:,0]
    report=dict(status='completed',models=names,concepts=concepts,dimensions=[64,128,1024],
        h_coordinates='PickScore post-layernorm pooled CLS before visual projection, dimension 1280',
        h_formula='H_fit = mean raw grad_v(reward) grad_v(reward)^T; no centering or per-gradient normalization',
        semantic_transport='Q_k = orth(W U_k); project original shared-space text differences and normalized image differences onto Q_k. This transports the pooled subspace, not its eigenvalue metric.',
        geometry_formula='u_a(v)=normalize(grad_v(normalize(Wv) dot t_a)); restricted u=normalize(U_k U_k^T u_a); sensitivity=mean((grad_v r dot restricted_u)^2)',
        fit_prompts=int(len(set(ids[fit]))),evaluation_prompts=int(len(set(ids[held]))),fit_gradient_anchors=int(anchor_fit.sum()),evaluation_gradient_anchors=int(anchor_held.sum()),
        anchor_selection='First archived pair per prompt, no score/label-based selection; fit/evaluation prompts disjoint.',
        limitations=['H and its ranks are fitted on explanatory fit prompts, with all evaluation fits and banks fixed for bootstrap intervals.',
            'This is PickScore H. Students are compared as reward targets in the same transported teacher subspace; their own patch-coordinate H matrices are not estimated here.',
            'Shared-space readouts and pooled-coordinate local geometry are separate tests; raw sensitivities are not comparable to student token coordinates.',
            'All model scores and original accuracies remain unchanged. This is an explanation experiment, not a compressed-model evaluation.',
            'Selected validation data, possible teacher training overlap, fixed authored concept bank, and frozen checkpoints limit generalization.',
            'Bounds condition on fitted subspace; they exclude subspace-estimation uncertainty. Split-half subspace diagnostics are descriptive.',
            '40 correlated concepts do not span 64 or 128 dimensions. Random controls also use 40 directions, with 20 additional seeds.',
            'The cached BF16/FP32 mixed representations are reused; no new image inference.'],
        finite_difference_max_relative_error=max(checks),fit_trace=fit_trace,eigenvalues=vals.tolist(),conditions={})
    save=dict(pooled_basis128=u,eigenvalues=vals,anchor_images=c['image_keys'][anchors],anchor_prompt_ids=anchor_ids,anchor_fit=anchor_fit)
    prediction_errors={};advantage_draws=[];advantage_points=[]
    for rank in [None,64,128]:
        key='full' if rank is None else str(rank);print('CONDITION',key,flush=True)
        basis=np.eye(1024) if rank is None else mapped_basis(w,u[:,:rank]);save['shared_basis_'+key]=basis
        projected_delta=delta@basis;directions=unit(projected_delta.mean(1));features=(image_delta@basis)@directions.T
        retained=np.sum((axes@basis)**2,axis=1)
        random=(image_delta@basis)@unit(np.random.default_rng(329).normal(size=(40,basis.shape[1]))).T
        result=dict(shared_dimension=basis.shape[1],concept_shared_norm_squared_retained=retained.tolist(),
                    projected_concept_rank=int(np.linalg.matrix_rank(directions)),regression={},reward_correlations={},advantage_correlations={},wording_agreement=[])
        for j,name in enumerate(names):
            result['regression'][name]=regression(features,random,native,targets[:,j],fit,ids)
            preds=[ridge_predict(np.column_stack([native,xx]),targets[:,j],fit,ids)[0] for xx in [features,random]]
            prediction_errors[key,name]=grouped(np.column_stack([(targets[held,j]-pp[held])**2 for pp in preds]),ids[held])
            result['reward_correlations'][name]=correlation_bounds(features[held],targets[held,j],ids[held])
            if j<3:result['advantage_correlations'][name]=correlation_bounds((features*(2*labels-1)[:,None])[held],(correct[:,3]-correct[:,j])[held],ids[held])
            if j<3 and rank is not None:
                pt,bt=correlation_draws((features*(2*labels-1)[:,None])[held],(correct[:,3]-correct[:,j])[held],ids[held])
                advantage_points.append(pt);advantage_draws.append(bt)
        for i,dd in enumerate(projected_delta):result['wording_agreement'].append(wording_stats(dd,bank['concepts'][i]['pairs']))
        random_r2=[]
        for seed in range(330,350):
            rx=(image_delta@basis)@unit(np.random.default_rng(seed).normal(size=(40,basis.shape[1]))).T
            values=[]
            for j in range(4):
                pred=ridge_predict(np.column_stack([native,rx]),targets[:,j],fit,ids)[0]
                m=grouped(np.column_stack([targets[held,j],targets[held,j]**2,(targets[held,j]-pred[held])**2]),ids[held]).mean(0)
                values.append(float(1-m[2]/(m[1]-m[0]**2)))
            random_r2.append(values)
        result['additional_random_seeds']=list(range(330,350));result['additional_random_r2']=random_r2
        if rank is None:
            deriv=full_deriv;norm_retained=np.ones_like(ds_norm2);egk=eg
            fit_capture=1.;held_capture=1.
        else:
            uu=u[:,:rank];egk=eg@uu
            dsp=((tw@uu)[None,:,:]-coeff[:,:,None]*(zw@uu)[:,None,:])/en[:,None,None]
            dsp_norm=np.linalg.norm(dsp,axis=-1);assert dsp_norm.min()>1e-12
            norm_retained=dsp_norm**2/ds_norm2
            deriv=np.einsum('nk,nak->na',egk,dsp)/dsp_norm
            fit_capture=float(vals[:rank].sum()/fit_trace)
            e=grouped(np.sum(egk*egk,axis=1)[:,None],eids)[:,0]
            held_capture=bounds(e.mean()/energy_total.mean(),(bw@e)/(bw@energy_total))
        ev=grouped(deriv**2,eids);nr=grouped(norm_retained,eids)
        result['geometry']=dict(fit_gradient_energy_captured=fit_capture,held_gradient_energy_captured=held_capture,
            sensitivity=bounds(ev.mean(0),bw@ev),local_concept_norm_squared_retained=bounds(nr.mean(0),bw@nr))
        ru=unit(np.random.default_rng(329).normal(size=(256,egk.shape[1])))
        random_energy=grouped((egk@ru.T)**2,eids).mean(0)
        result['geometry']['random_energy_quantiles']=np.quantile(random_energy,[.05,.5,.95]).tolist()
        result['geometry']['isotropic_expectation']=float(np.sum(egk*egk,axis=1).mean()/egk.shape[1])
        report['conditions'][key]=result;save['pair_concept_readouts_'+key]=features
        report['status']='running'
        (out/'analysis.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    # Shared bootstrap draws pair both ranks, all students, and all concepts.
    pts=np.stack(advantage_points);boots=np.stack(advantage_draws,axis=1);se=boots.std(0,ddof=1)
    critical=float(np.quantile(np.divide(abs(boots-pts),se,out=np.zeros_like(boots),where=se>1e-12).reshape(2500,-1).max(1),.95))
    simultaneous=np.clip(np.stack([pts-critical*se,pts+critical*se],axis=-1),-1,1)
    for ri,key in enumerate(['64','128']):
        report['conditions'][key]['paired_changes_from_full']={}
        for j,name in enumerate(names):
            if j<3:report['conditions'][key]['advantage_correlations'][name]['simultaneous_240_ci95']=simultaneous[ri*3+j].tolist()
            moments=grouped(np.column_stack([targets[held,j],targets[held,j]**2]),ids[held]);ww=weights(len(moments));bb=ww@moments
            var=moments[:,1].mean()-moments[:,0].mean()**2;vb=bb[:,1]-bb[:,0]**2
            diff=prediction_errors['full',name]-prediction_errors[key,name]
            change=diff.mean(0)/var;boot=(ww@diff)/vb[:,None]
            report['conditions'][key]['paired_changes_from_full'][name]=dict(concept_r2=bounds(change[0],boot[:,0]),random_r2=bounds(change[1],boot[:,1]),concept_minus_random_gain=bounds(change[0]-change[1],boot[:,0]-boot[:,1]))
    report['advantage_joint_bands']='Approximate simultaneous 95% bands across 40 concepts x 3 students x 2 ranks = 240 associations; pointwise and within-40 bands also retained.'
    # Independent fit-prompt halves: no evaluation information used.
    fit_g=g[anchor_fit];half=np.repeat(np.arange(len(fit_g)//2)%2==0,2)
    _,left=top_basis(fit_g[half],128);_,right=top_basis(fit_g[~half],128)
    report['split_half_basis_stability']={str(k):dict(mean_squared_principal_cosine=float(np.mean(np.linalg.svd(left[:,:k].T@right[:,:k],compute_uv=False)**2)),note='Two disjoint fit-prompt halves; not a confidence interval.') for k in [64,128]}
    prior=read(a.teacher/'analysis.json')['teacher_regression']['pickscore_readouts']['r2']['estimate']
    np.testing.assert_allclose(report['conditions']['full']['regression']['PickScore']['r2']['estimate'],prior,atol=2e-6)
    report['full_space_r2_replication_max_error']=float(np.max(abs(np.array(prior)-report['conditions']['full']['regression']['PickScore']['r2']['estimate'])))
    report['status']='completed'
    np.savez_compressed(out/'subspace-arrays.npz',**save)
    (out/'analysis.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    print('COMPLETED',out,flush=True)


if __name__=='__main__':main()
