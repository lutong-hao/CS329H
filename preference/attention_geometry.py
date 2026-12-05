"""Empirical uncentered reward-gradient spectrum in SigLIP patch coordinates.

Uses fixed, prompt-balanced observed Pick-a-Pic pairs, not a teacher/student
anchor bank. Nonzero eigenvalues of H=G.T@G/M are computed via G@G.T/M.
The native-score branch is differentiated through the frozen SigLIP MAP pooler.
"""
import argparse
import hashlib
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from safetensors import safe_open
from transformers import AutoConfig
from transformers.models.siglip.modeling_siglip import SiglipMultiheadAttentionPoolingHead
from attention import AttentionReward, CONFIG, SIGNATURE, REV, write_json


def digest(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def spectrum(gram):
    gram = (gram + gram.T) / 2
    raw = torch.linalg.eigvalsh(gram.double()).flip(0).numpy()
    scale = max(float(raw[0]), 1e-30)
    if raw.min() < -1e-5 * scale:
        raise ValueError('Gram matrix not positive semidefinite within numerical tolerance')
    eig = np.maximum(raw, 0)
    total = eig.sum()
    if total <= 0:
        raise ValueError('Zero gradient energy')
    p = eig / total
    cum = np.cumsum(p)
    return dict(eigenvalues=eig.tolist(), cumulative_energy=cum.tolist(), trace=float(total),
                top1_energy=float(p[0]), top10_energy=float(p[:10].sum()),
                dimensions={str(q):int(np.searchsorted(cum, q) + 1) for q in (.5,.9,.95,.99)},
                participation_ratio=float(1 / np.square(p).sum()),
                entropy_effective_rank=float(np.exp(-(p[p>0]*np.log(p[p>0])).sum())),
                rank_above_relative_1e_6=int((eig > scale * 1e-6).sum()),
                mean_gradient_energy_fraction=float(gram.sum() / len(gram) / total),
                minimum_raw_eigenvalue=float(raw.min()))


def self_test():
    torch.manual_seed(329)
    g = torch.randn(13, 7, dtype=torch.float64)
    a = torch.linalg.eigvalsh(g.T @ g / len(g))
    b = torch.linalg.eigvalsh(g @ g.T / len(g))[-7:]
    assert torch.allclose(a,b,atol=1e-10,rtol=1e-10)
    v = torch.randn(7, dtype=torch.float64)
    linear = v.repeat(13,1)
    s = spectrum(linear @ linear.T / 13)
    assert abs(s['participation_ratio']-1) < 1e-10
    assert abs(s['trace']-float(v@v)) < 1e-10
    assert abs(s['mean_gradient_energy_fraction']-1) < 1e-10
    print('GEOMETRY_SELF_TEST passed: dual spectrum, linear rank-one, uncentered mean',flush=True)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--root',type=Path,default=Path('.'))
    parser.add_argument('--out',type=Path,default=Path('geometry-analysis/best'))
    parser.add_argument('--checkpoint',type=Path,default=Path('geometry-analysis/source-best.pt'))
    parser.add_argument('--prompts',type=int,default=512)
    parser.add_argument('--batch',type=int,default=4)
    parser.add_argument('--seed',type=int,default=32918)
    parser.add_argument('--split',choices=['train','validation'],default='train')
    parser.add_argument('--reuse',type=Path)
    parser.add_argument('--self-test',action='store_true')
    parser.add_argument('--large-head',action='store_true',help='Analyze the frozen 55.77M transformer head')
    parser.add_argument('--match-anchors',type=Path,help='Require identical anchor membership to a previous analysis')
    args=parser.parse_args()
    torch.set_num_threads(2)
    if args.self_test:
        self_test(); return
    self_test()
    os.chdir(args.root)
    out=args.out; out.mkdir(parents=True,exist_ok=True)
    checkpoint=torch.load(args.checkpoint,map_location='cpu',weights_only=True)
    if args.large_head:
        from attention_large import LargeAttentionReward, CONFIG as LARGE_CONFIG
        head_class, head_config = LargeAttentionReward, LARGE_CONFIG
    else:
        head_class, head_config = AttentionReward, CONFIG
    if checkpoint['manifest']!=SIGNATURE or checkpoint['revision']!=REV or checkpoint['settings']['config']!=head_config:
        raise ValueError('Checkpoint provenance mismatch')
    if args.large_head and not checkpoint['settings'].get('frozen_encoder'):
        raise ValueError('Large-head geometry requires a frozen-encoder checkpoint')
    head=head_class().eval().requires_grad_(False)
    head.load_state_dict(checkpoint['head'])
    config=AutoConfig.from_pretrained('model',local_files_only=True)
    if config.model_type!='siglip':
        raise ValueError('This pool reconstruction is for the installed SigLIP architecture')
    pool=SiglipMultiheadAttentionPoolingHead(config.vision_config).eval().requires_grad_(False)
    with safe_open('model/model.safetensors',framework='pt',device='cpu') as f:
        prefix='vision_model.head.'
        pool.load_state_dict({k[len(prefix):]:f.get_tensor(k) for k in f.keys() if k.startswith(prefix)})
    cache=Path('attention-cache')
    info=json.loads((cache/'index.json').read_text())
    if info['manifest']!=SIGNATURE or info['revision']!=REV:
        raise ValueError('Cache provenance mismatch')
    arrays={k:np.load(cache/(k+'.npy'),mmap_mode='r') for k in ('image','text','image_pooled','text_pooled','mask','image_done','text_done')}
    if not all(arrays[k+'_done'].all() for k in ('image','text')):
        raise ValueError('Cache incomplete')
    ti={k:i for i,k in enumerate(info['texts'])}; ii={k:i for i,k in enumerate(info['images'])}
    scale=json.loads((cache/'scale.json').read_text())['native_scale']
    manifest=Path('overnight-data/manifest.jsonl')
    if digest(manifest)!=SIGNATURE:
        raise ValueError('Dataset provenance mismatch')
    rows=[json.loads(s) for s in manifest.read_text().splitlines()]
    by_prompt={}
    for row in rows:
        if row['split']==args.split:
            by_prompt.setdefault(row['prompt'],[]).append(row)
    rng=np.random.default_rng(args.seed)
    prompts=sorted(by_prompt)
    rng.shuffle(prompts)
    if len(prompts)<args.prompts: raise ValueError('Insufficient distinct prompts')
    anchors=[]
    for prompt in prompts[:args.prompts]:
        candidates=by_prompt[prompt]; row=candidates[int(rng.integers(len(candidates)))]
        for image in row['images']:
            anchors.append(dict(prompt=prompt,image=image,pair_id=row['pair_id']))
    if args.match_anchors:
        expected=[json.loads(s) for s in args.match_anchors.read_text().splitlines()]
        if anchors!=expected:
            raise ValueError('Anchor membership differs from the requested comparison')
    (out/'anchors.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in anchors))
    m=len(anchors); shape=tuple(arrays['image'].shape[1:]); d=math.prod(shape)
    provenance=dict(checkpoint=str(args.checkpoint),checkpoint_sha256=digest(args.checkpoint),
        checkpoint_metrics=checkpoint.get('metrics'),checkpoint_step=checkpoint.get('step'),
        head_parameters=sum(p.numel() for p in head.parameters()),head_config=head_config,
        manifest_sha256=SIGNATURE,revision=REV,
        input_coordinates='post-layernorm image patch tokens, before reward projection and frozen MAP pooling',
        feature_shape=shape,ambient_dimension=d,anchor_images=m,anchor_prompts=args.prompts,
        images_per_prompt=2,split=args.split,seed=args.seed,dtype='float32 derivatives; float64 eigendecomposition',
        matrix='uncentered mean outer product of raw scalar-reward gradients; no centering or per-gradient normalization',
        anchor_limitations='Observed comparison images, not balanced teacher/original-student generations',
        sample_rank_limit=m,includes_native_branch=True,
        coordinate_warning='Spectrum depends on representation coordinates and scaling; not an intrinsic manifold dimension')
    write_json(out/'protocol.json',provenance)
    gmap=np.lib.format.open_memmap(out/'gradients.npy',mode='w+',dtype=np.float32,shape=(m,d))
    diagnostics=[]; started=time.monotonic(); first=0
    if args.reuse:
        old=json.loads((args.reuse/'protocol.json').read_text())
        for key in ('checkpoint_sha256','manifest_sha256','revision','input_coordinates','split','seed','dtype','includes_native_branch'):
            if old[key]!=provenance[key]: raise ValueError(f'Reuse provenance mismatch: {key}')
        old_anchors=[json.loads(s) for s in (args.reuse/'anchors.jsonl').read_text().splitlines()]
        first=len(old_anchors)
        if anchors[:first]!=old_anchors or first>m or not (args.reuse/'success').exists():
            raise ValueError('Reuse anchor prefix mismatch or incomplete run')
        previous=np.load(args.reuse/'gradients.npy',mmap_mode='r')
        if previous.shape!=(first,d): raise ValueError('Reuse gradient shape mismatch')
        for start in range(0,first,64): gmap[start:start+64]=previous[start:start+64]
        diagnostics=json.loads((args.reuse/'anchor-diagnostics.json').read_text())
        write_json(out/'gradient-checks.json',json.loads((args.reuse/'gradient-checks.json').read_text()))
        provenance['reused_gradient_rows']=first
        provenance['reuse_source']=str(args.reuse)
        write_json(out/'protocol.json',provenance)
        print('GEOMETRY_REUSED',first,'gradients',flush=True)
    def score(v,t,mask,tp):
        pooled=F.normalize(pool(v),dim=-1)
        native=scale*(pooled*tp).sum(-1)
        return head(t,mask,v,native),pooled
    for start in range(first,m,args.batch):
        batch=anchors[start:start+args.batch]
        ix=[ii[r['image']] for r in batch]; tx=[ti[r['prompt']] for r in batch]
        def get(k,ids): return torch.from_numpy(np.array(arrays[k][ids],copy=True)).float()
        v=get('image',ix).requires_grad_(True); t=get('text',tx); mask=get('mask',tx).bool(); tp=get('text_pooled',tx)
        scores,pooled=score(v,t,mask,tp)
        grad=torch.autograd.grad(scores.sum(),v)[0]
        if not torch.isfinite(grad).all(): raise ValueError('Nonfinite gradient')
        if start==0:
            with torch.no_grad():
                cached_native=scale*(get('image_pooled',ix)*tp).sum(-1)
                cached_scores=head(t,mask,v,cached_native)
                pool_cos=F.cosine_similarity(pooled,get('image_pooled',ix)).min().item()
                delta=(scores-cached_scores).abs().max().item()
            direction=grad[0:1].detach()/grad[0:1].norm()
            analytic=float((grad[0:1]*direction).sum())
            checks=[]
            for eps in (.01,.003):
                with torch.no_grad():
                    plus,_=score(v[0:1]+eps*direction,t[:1],mask[:1],tp[:1])
                    minus,_=score(v[0:1]-eps*direction,t[:1],mask[:1],tp[:1])
                finite=float((plus-minus)/(2*eps)); rel=abs(finite-analytic)/max(abs(analytic),1e-12)
                checks.append(dict(epsilon=eps,analytic=analytic,finite_difference=finite,relative_error=rel))
            single=v[:1].detach().clone().requires_grad_(True)
            single_score,_=score(single,t[:1],mask[:1],tp[:1])
            single_grad=torch.autograd.grad(single_score.sum(),single)[0]
            batch_error=float((single_grad-grad[:1]).norm()/grad[:1].norm())
            verify=dict(pool_reconstruction_min_cosine=pool_cos,max_score_delta_from_cached_pool=delta,
                        finite_differences=checks,batch_gradient_relative_error=batch_error)
            write_json(out/'gradient-checks.json',verify)
            if pool_cos<.999 or min(c['relative_error'] for c in checks)>.03 or batch_error>.001:
                raise ValueError(f'Gradient validation failed: {verify}')
            print('GEOMETRY_GRADIENT_CHECKS',json.dumps(verify),flush=True)
        gmap[start:start+len(batch)]=grad.detach().reshape(len(batch),-1).numpy()
        for j,row in enumerate(batch):
            diagnostics.append(dict(pair_id=row['pair_id'],image=row['image'],score=float(scores[j].detach()),gradient_norm=float(grad[j].norm())))
        if (start+len(batch))%64==0 or start+len(batch)==m:
            gmap.flush()
            print('GEOMETRY_GRADIENTS',start+len(batch),'/',m,'seconds',round(time.monotonic()-started,2),flush=True)
    gmap.flush();write_json(out/'anchor-diagnostics.json',diagnostics)
    print('GEOMETRY_GRAM_START',m,d,flush=True)
    gram=torch.zeros(m,m,dtype=torch.float64)
    # Blockwise accumulation avoids constructing the d x d matrix (>1 TB).
    for col in range(0,d,8192):
        block=torch.from_numpy(np.array(gmap[:,col:col+8192],copy=True))
        gram.add_((block@block.T).double())
    gram/=m
    torch.save(gram,out/'gram.pt')
    results={'protocol':provenance,'gradient_checks':json.loads((out/'gradient-checks.json').read_text()),
             'spectrum':spectrum(gram),'sample_size_checks':{}}
    for n in (128,256,512,1024,m):
        if n<=m:
            results['sample_size_checks'][str(n)]=spectrum(gram[:n,:n]*(m/n))
    # Fit a subspace on one prompt group, evaluate sensitivity on disjoint anchors.
    n=(m//4)*2
    if n>=2:
        val,vec=torch.linalg.eigh(gram[:n,:n])
        val=val.flip(0);vec=vec.flip(1)
        keep=val>val[0]*1e-10
        projected=(vec[:,keep].T@gram[:n,n:]).square().sum(1)/val[keep]
        denominator=torch.trace(gram[n:,n:])
        crossfit=projected.cumsum(0)/denominator
        if crossfit[-1]>1.0001: raise ValueError('Cross-anchor projection exceeds full energy')
        results['cross_anchor_subspace_check']={
            'basis_anchor_images':n,'evaluation_anchor_images':m-n,
            'basis_and_evaluation_prompts_disjoint':True,
            'note':'Anchors are disjoint for subspace fitting only; reward model saw training split.',
            'captured_energy':{str(k):float(crossfit[k-1]) for k in sorted(set([1,8,16,32,64,128,256,512,n])) if k<=len(crossfit)}}
    results['seconds']=time.monotonic()-started
    write_json(out/'report.json',results)
    np.savetxt(out/'eigenvalues.csv',np.column_stack([np.arange(1,m+1),results['spectrum']['eigenvalues'],results['spectrum']['cumulative_energy']]),delimiter=',',header='index,eigenvalue,cumulative_energy',comments='')
    summary={k:v for k,v in results['spectrum'].items() if k not in ('eigenvalues','cumulative_energy')}
    print('GEOMETRY_COMPLETE',json.dumps(summary),'seconds',round(results['seconds'],2),flush=True)
    (out/'success').touch()

if __name__=='__main__': main()
