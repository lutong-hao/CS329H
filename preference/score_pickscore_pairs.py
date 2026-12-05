"""Offline PickScore inference on exactly the archived semantic-study pairs.

No training or VM lifecycle operations. Resume files are bound to input hashes.
"""
import argparse
import hashlib
import json
import time
from pathlib import Path
import numpy as np


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(4*1024*1024), b''):
            digest.update(block)
    return digest.hexdigest()


def write(path, value):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False)+'\n')
    temporary.replace(path)


def log(stage, **values):
    print(json.dumps(dict(stage=stage, utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()), **values)), flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--run', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--root', type=Path, default=Path('/opt/siglip-attention'))
    p.add_argument('--data', type=Path, default=Path('/mnt/pickapic360k/run/data'))
    p.add_argument('--batch', type=int, default=8)
    p.add_argument('--seconds', type=int, default=7200)
    a = p.parse_args(); a.out.mkdir(parents=True, exist_ok=True)
    started=time.monotonic()
    import torch
    import torch.nn.functional as F
    from transformers import CLIPModel, CLIPProcessor
    from PIL import Image, ImageOps
    torch.set_num_threads(2); torch.set_num_interop_threads(1)
    rows=[json.loads(l) for l in (a.run/'validation-rows.jsonl').read_text().splitlines()]
    keys=sorted({k for r in rows for k in r['images']}); key_index={k:i for i,k in enumerate(keys)}
    identity=dict(rows_sha256=sha(a.run/'validation-rows.jsonl'),teacher_sha256=sha(a.root/'pretrained-geometry/models/pickscore/model.safetensors'),
        student_scores_sha256=sha(a.run/'image-scores.npz'),text_sha256=sha(a.run/'pickscore-text.npz'),pairs=len(rows),unique_images=len(keys))
    expected=json.loads((a.run/'pickscore-concepts.json').read_text())['checkpoint_sha256']
    assert identity['teacher_sha256']==expected
    if (a.out/'identity.json').exists():
        assert json.loads((a.out/'identity.json').read_text())==identity
    else: write(a.out/'identity.json',identity)
    def check_time():
        if time.monotonic()-started>a.seconds:
            raise TimeoutError('Evaluation runtime cap reached; partial cache retained')
    def source(key):
        assert Path(key).name==key
        for base in [a.data,a.root/'large-attention-v1/data',a.root/'overnight-data']:
            candidate=base/'images'/(key+'.jpg')
            if candidate.exists(): return candidate
        raise FileNotFoundError(key)
    paths=[source(k) for k in keys]
    path=a.root/'pretrained-geometry/models/pickscore'
    model=CLIPModel.from_pretrained(path,local_files_only=True).float().eval().requires_grad_(False)
    processor=CLIPProcessor.from_pretrained(path,local_files_only=True,use_fast=False)
    text=np.load(a.run/'pickscore-text.npz'); text_index={s:i for i,s in enumerate(text['prompt_ids'])}
    assert all(r['prompt'] in text_index for r in rows)
    text_features=text['prompt_embeddings'].astype(np.float32)
    scale=float(model.logit_scale.exp()); assert abs(scale-float(text['logit_scale']))<1e-5
    with torch.no_grad():
        prompts=[rows[i]['prompt'] for i in range(8)]
        inputs=processor(text=prompts,padding='max_length',truncation=True,max_length=77,return_tensors='pt')
        recomputed=F.normalize(model.get_text_features(**inputs),dim=-1).numpy()
    text_error=float(abs(recomputed-np.stack([text_features[text_index[s]] for s in prompts])).max())
    assert text_error<2e-5
    def pixels(indices):
        images=[]
        for i in indices:
            with Image.open(paths[i]) as image:
                images.append(ImageOps.exif_transpose(image).convert('RGB'))
        return processor(images=images,return_tensors='pt')['pixel_values']
    @torch.inference_mode()
    def encode(indices,bf16=True):
        px=pixels(indices)
        with torch.autocast('cpu',dtype=torch.bfloat16,enabled=bf16):
            pooled=model.vision_model(px).pooler_output
        # FP32 projection/normalization reduces rounding near ranking ties.
        pooled=pooled.float()
        z=F.normalize(model.visual_projection(pooled),dim=-1)
        return pooled.numpy(),z.numpy()
    count=min(16,len(keys)); audit_indices=np.linspace(0,len(keys)-1,count,dtype=int)
    t=time.monotonic(); _,z32=encode(audit_indices,False); fp32_seconds=time.monotonic()-t
    t=time.monotonic(); _,z16=encode(audit_indices,True); bf16_seconds=time.monotonic()-t
    audit_prompt=np.stack([text_features[text_index[rows[i]['prompt']]] for i in range(count)])
    audit_error=float(abs(np.sum((z32-z16)*audit_prompt,axis=1)).max())
    benchmark=dict(images=count,fp32_seconds=fp32_seconds,bf16_seconds=bf16_seconds,
        estimated_bf16_full_seconds=bf16_seconds/count*len(keys),cached_text_max_abs_error=text_error,
        audit_max_cosine_score_error=audit_error,near_tie_cosine_threshold=max(.002,4*audit_error),
        precision='BF16 vision encoder, FP32 projection, normalization, and score; near ties rerun FP32',
        logit_scale=scale)
    write(a.out/'benchmark.json',benchmark); log('benchmark',**benchmark)
    if benchmark['estimated_bf16_full_seconds']>a.seconds*.85:
        raise RuntimeError('Measured throughput would exceed this run time cap')
    cached=a.out/'image-cache.npz'
    if cached.exists():
        c=np.load(cached); assert c['keys'].tolist()==keys
        pooled=c['pooled']; embeddings=c['embeddings']; complete=c['complete']; precise=c['precise']
    else:
        pooled=np.zeros((len(keys),model.config.vision_config.hidden_size),dtype=np.float32)
        embeddings=np.zeros((len(keys),model.config.projection_dim),dtype=np.float32)
        complete=np.zeros(len(keys),dtype=bool);precise=np.zeros(len(keys),dtype=bool)
    def save_cache():
        tmp=a.out/'image-cache.tmp.npz'
        np.savez(tmp,keys=np.array(keys),pooled=pooled,embeddings=embeddings,complete=complete,precise=precise)
        tmp.replace(cached)
    missing=np.flatnonzero(~complete)
    for start in range(0,len(missing),a.batch):
        check_time(); ix=missing[start:start+a.batch]
        pooled[ix],embeddings[ix]=encode(ix);complete[ix]=True
        if start%(a.batch*32)==0 or start+a.batch>=len(missing):
            save_cache(); log('image_encoding',complete=int(complete.sum()),total=len(keys),seconds=time.monotonic()-started)
    image_indices=np.array([[key_index[k] for k in r['images']] for r in rows])
    prompt_indices=np.array([text_index[r['prompt']] for r in rows])
    def cosine_scores():
        return np.sum(embeddings[image_indices]*text_features[prompt_indices,None,:],axis=-1)
    scores=cosine_scores()
    near=abs(scores[:,0]-scores[:,1])<benchmark['near_tie_cosine_threshold']
    refine=np.unique(image_indices[near]);refine=refine[~precise[refine]]
    before=np.sign(scores[:,0]-scores[:,1])
    for start in range(0,len(refine),a.batch):
        check_time();ix=refine[start:start+a.batch]
        pooled[ix],embeddings[ix]=encode(ix,False);precise[ix]=True
        if start%(a.batch*32)==0 or start+a.batch>=len(refine):
            save_cache();log('fp32_near_ties',complete=min(start+a.batch,len(refine)),total=len(refine),seconds=time.monotonic()-started)
    # Both images in initially near-tied pairs are now FP32. Reusing a refined
    # image may also improve another pair; record every resulting decision flip.
    scores=cosine_scores()
    np.savez_compressed(a.out/'teacher-scores.npz',scores=scores*scale,cosine_scores=scores,
        embeddings=embeddings,image_keys=np.array(keys),pair_ids=np.array([r['pair_id'] for r in rows]),
        prompt_ids=np.array([r['prompt'] for r in rows]),labels=np.array([r['label'] for r in rows]),
        image_indices=image_indices,fp32_images=precise,initial_near_tie_pairs=near)
    write(a.out/'precision.json',dict(initial_near_tie_pairs=int(near.sum()),fp32_images=int(precise.sum()),
        decision_flips_after_refinement=int((before!=np.sign(scores[:,0]-scores[:,1])).sum())))
    # Actual image-conditioned geometry in PickScore's post-LN pooled coordinates.
    # This is distinct from the original prompt-only ambient shared-space control.
    g=np.load(a.run/'geometry.npz');axes=text['axes'].astype(np.float32)
    W=model.visual_projection.weight.detach().numpy(); projections=[];norms=[];finite_checks=[]
    for j,(key,prompt) in enumerate(zip(g['images'],g['prompt_ids'])):
        check_time();i=key_index[str(key)]
        # Use FP32 anchor features for the local probe regardless of ranking precision.
        v,_=encode([i],False);v=v[0];q=W@v;n=np.linalg.norm(q);z=q/n
        t=text_features[text_index[str(prompt)]]
        ds=(axes-(axes@z)[:,None]*z)@W/n
        dr=scale*(t-z*np.dot(z,t))@W/n
        u=ds/np.linalg.norm(ds,axis=1)[:,None]
        projections.append(u@dr);norms.append(np.linalg.norm(dr))
        if j<3:
            k=int(np.argmax(abs(u@dr)));h=.01
            score=lambda value:scale*np.dot((W@value)/np.linalg.norm(W@value),t)
            fd=(score(v+h*u[k])-score(v-h*u[k]))/(2*h)
            finite_checks.append(dict(analytic=float(u[k]@dr),finite_difference=float(fd)))
        if j%32==0:log('geometry',anchors=j,total=len(g['images']))
    np.savez_compressed(a.out/'teacher-geometry.npz',projections=np.array(projections),reward_norm=np.array(norms),prompt_ids=g['prompt_ids'],images=g['images'])
    write(a.out/'geometry-protocol.json',dict(coordinates='Post-layernorm CLS pooled image vector before visual projection, dimension 1280',
        formula='s_a(v)=normalize(Wv) dot t_a; u_a=grad(s_a)/norm(grad(s_a)); L_a=mean((grad(reward) dot u_a)^2)',
        anchors=len(projections),same_anchors_as_student=True,finite_difference_checks=finite_checks,
        limitation='PickScore and SigLIP pooled/patch coordinates differ. Raw sensitivity magnitudes are not directly comparable. No additive native/learned branch decomposition exists for PickScore. Feature perturbations are not image edits.'))
    write(a.out/'success.json',dict(seconds=time.monotonic()-started,completed_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),**identity))
    log('complete',seconds=time.monotonic()-started)


if __name__=='__main__':main()
