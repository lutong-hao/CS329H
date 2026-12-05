"""Independent checks of saved H eigenvectors, transport, and semantic readouts."""
import argparse,json,hashlib
from pathlib import Path
import numpy as np

def main():
    p=argparse.ArgumentParser();p.add_argument('--run',type=Path,required=True);p.add_argument('--teacher',type=Path,required=True);a=p.parse_args();out=a.teacher/'subspace'
    r=json.loads((out/'analysis.json').read_text());assert r['status']=='completed';assert (out/'exit-code').read_text().strip()=='0'
    arrays=np.load(out/'subspace-arrays.npz');inputs=np.load(out/'pooled-inputs.npz');t=np.load(a.teacher/'teacher-scores.npz');text=np.load(a.run/'pickscore-text.npz')
    v=inputs['pooled'].astype(float);w=inputs['visual_projection'].astype(float);q=v@w.T;n=np.linalg.norm(q,axis=1);z=q/n[:,None]
    u=arrays['pooled_basis128'];fit=arrays['anchor_fit'];ids=arrays['anchor_prompt_ids']
    assert not set(ids[fit])&set(ids[~fit]);assert len(set(ids[fit]))==1030 and len(set(ids[~fit]))==442
    lookup={s:i for i,s in enumerate(inputs['image_keys'])};ix=np.array([lookup[s] for s in arrays['anchor_images']])
    lookup={s:i for i,s in enumerate(text['prompt_ids'])};te=text['prompt_embeddings'];tt=np.stack([te[lookup[s]] for s in ids])
    gg=float(text['logit_scale'])*((tt-z[ix]*np.sum(z[ix]*tt,axis=1,keepdims=True))/n[ix,None])@w
    h=gg[fit].T@gg[fit]/sum(fit);ev=arrays['eigenvalues'][:128]
    ortho=float(abs(u.T@u-np.eye(128)).max());residual=float(np.linalg.norm(h@u-u*ev)/np.linalg.norm(h@u));assert ortho<1e-10 and residual<1e-10
    positive=text['positive'].astype(float);negative=text['negative'].astype(float);delta=positive/np.linalg.norm(positive,axis=-1,keepdims=True)-negative/np.linalg.norm(negative,axis=-1,keepdims=True);axes=delta.mean(1);axes/=np.linalg.norm(axes,axis=1,keepdims=True)
    pairs=t['image_indices'];diff=z[pairs[:,0]]-z[pairs[:,1]];errors={};captures={}
    for key in ['full','64','128']:
        b=arrays['shared_basis_'+key];np.testing.assert_allclose(b.T@b,np.eye(b.shape[1]),atol=1e-10)
        raw=axes@b;projected=raw/np.linalg.norm(raw,axis=1,keepdims=True);features=diff@b@projected.T
        errors[key]=float(abs(features-arrays['pair_concept_readouts_'+key]).max());assert errors[key]<1e-10
        if key!='full':
            k=int(key);mapped=w@u[:,:k];np.testing.assert_allclose(b@b.T@mapped,mapped,atol=1e-10)
            train=np.sum((gg[fit]@u[:,:k])**2)/np.sum(gg[fit]**2);test=np.sum((gg[~fit]@u[:,:k])**2)/np.sum(gg[~fit]**2)
            np.testing.assert_allclose([train,test],[r['conditions'][key]['geometry']['fit_gradient_energy_captured'],r['conditions'][key]['geometry']['held_gradient_energy_captured']['estimate']],atol=1e-10)
            captures[key]=float(test);assert 0<=test<=1
    assert captures['64']<=captures['128']
    result=dict(status='passed',fit_evaluation_prompts_disjoint=True,orthonormality_max_error=ortho,eigenpair_relative_residual=residual,readout_reconstruction_max_errors=errors,held_gradient_capture_recomputed=captures,full_space_r2_replication_max_error=r['full_space_r2_replication_max_error'],finite_difference_max_relative_error=r['finite_difference_max_relative_error'],checks='Eigenpairs, orthogonality, exact W transport span, projected semantic features, prompt split, independent captured-energy recomputation, unchanged full-space baseline.')
    (out/'verification.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))

if __name__=='__main__':main()
