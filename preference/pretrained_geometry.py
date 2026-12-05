"""Trained PickScore/ImageReward reward-gradient second moments on fixed anchors.

All parameters are frozen. Gradients are of each scalar reward, not of the
pairwise loss. H is uncentered and gradients are not normalized per example.
"""
import argparse
import hashlib
import importlib
import json
import math
import sys
import time
import types
from pathlib import Path

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F


def write(path, data):
    path.write_text(json.dumps(data, indent=2) + '\n')


def digest(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def spectrum(gram):
    gram = (gram + gram.T) / 2
    raw = torch.linalg.eigvalsh(gram.double()).flip(0).numpy()
    if raw.min() < -max(raw[0], 1e-30) * 1e-6:
        raise ValueError('Non-PSD Gram matrix')
    eig = np.maximum(raw, 0)
    p = eig / eig.sum()
    cum = np.cumsum(p)
    return dict(eigenvalues=eig.tolist(), cumulative_energy=cum.tolist(),
                trace=float(eig.sum()), top1_energy=float(p[0]),
                top10_energy=float(p[:10].sum()),
                dimensions={str(q): int(np.searchsorted(cum, q) + 1) for q in (.5, .9, .95, .99)},
                participation_ratio=float(1 / (p*p).sum()),
                entropy_effective_rank=float(np.exp(-(p[p>0]*np.log(p[p>0])).sum())),
                mean_gradient_energy_fraction=float(gram.sum()/len(gram)/eig.sum()),
                minimum_raw_eigenvalue=float(raw.min()))


def summarize(g, out, protocol, diagnostics, checks):
    m, d = g.shape
    gram = torch.zeros((m,m), dtype=torch.float64)
    for start in range(0,d,4096):
        block = torch.from_numpy(np.array(g[:,start:start+4096],copy=True)).double()
        gram += block @ block.T / m
    np.save(out/'gram.npy', gram.numpy())
    report = dict(protocol=protocol, spectrum=spectrum(gram), gradient_checks=checks)
    report['sample_size_checks'] = {str(n):spectrum(gram[:n,:n]*m/n)
                                   for n in sorted(set([128,256,512,m])) if n<=m}
    n = (m//4)*2
    if n>=2:
        vals, vecs = torch.linalg.eigh(gram[:n,:n])
        vals, vecs = vals.flip(0), vecs.flip(1)
        keep = vals > vals[0]*1e-10
        captured = ((vecs[:,keep].T @ gram[:n,n:]).square().sum(1)/vals[keep]).cumsum(0)
        captured /= torch.trace(gram[n:,n:])
        assert captured[-1] <= 1.00001
        report['cross_anchor_subspace_check'] = dict(
            basis_anchor_images=n,evaluation_anchor_images=m-n,
            prompts_disjoint=True, note='Disjoint for subspace estimation, not a guarantee of exclusion from model pretraining.',
            captured_energy={str(k):float(captured[k-1]) for k in [1,8,16,32,64,128,256,512,n] if k<=len(captured)})
    write(out/'report.json',report)
    write(out/'anchor-diagnostics.json',diagnostics)
    np.savetxt(out/'eigenvalues.csv',np.column_stack([np.arange(1,m+1),report['spectrum']['eigenvalues'],report['spectrum']['cumulative_energy']]),
               delimiter=',',header='index,eigenvalue,cumulative_energy',comments='')
    (out/'success').touch()
    print('SPECTRUM_DONE',out.name,json.dumps({k:v for k,v in report['spectrum'].items() if k not in ['eigenvalues','cumulative_energy']}),flush=True)


def gradient_check(score, v, grad):
    # Use both the steepest direction and an independent random direction.
    torch.manual_seed(123)
    checks=[]
    for label,direction in [('gradient',grad.detach()),('random',torch.randn_like(v))]:
        direction=direction/direction.norm()
        analytic=float((grad*direction).sum())
        for eps in ((.1,.03) if label=='gradient' else (1.,3.)):
            with torch.no_grad():
                finite=float((score(v+eps*direction)-score(v-eps*direction)).sum()/(2*eps))
            checks.append(dict(direction=label,epsilon=eps,analytic=analytic,finite_difference=finite,
                               relative_error=abs(finite-analytic)/max(abs(analytic),1e-8)))
    for label in ('gradient','random'):
        if min(x['relative_error'] for x in checks if x['direction']==label)>.03:
            raise ValueError(f'Finite difference failed: {checks}')
    return checks


class PickScore:
    def __init__(self, root):
        from transformers import CLIPModel, CLIPProcessor
        path=root/'models/pickscore'
        self.model=CLIPModel.from_pretrained(path,local_files_only=True,attn_implementation='eager').float().eval().requires_grad_(False)
        self.processor=CLIPProcessor.from_pretrained(path,local_files_only=True,use_fast=False)
        self.weights=path/'model.safetensors'
        self.details=dict(architecture=self.model.config.to_dict(),parameters=sum(p.numel() for p in self.model.parameters()))
        self.coordinates={
            'pickscore-tokens':'Input to final vision transformer block, CLS plus spatial tokens; reward includes last block, CLS selection, post-LN, projection, L2 normalization and text dot product',
            'pickscore-pooled':'Post-layernorm CLS image embedding before learned visual projection and L2 normalization',
            'pickscore-normalized':'L2-normalized projected image embedding; ambient Euclidean derivative, an analytic prompt-only control'}

    def extract(self, images, prompts):
        px=self.processor(images=images,return_tensors='pt')['pixel_values']
        text=self.processor(text=prompts,padding=True,truncation=True,max_length=77,return_tensors='pt')
        with torch.no_grad():
            vision=self.model.vision_model(px,output_hidden_states=True)
            tp=F.normalize(self.model.get_text_features(**text),dim=-1)
            scale=self.model.logit_scale.exp()
            def from_pooled(v):
                return scale*(F.normalize(self.model.visual_projection(v),dim=-1)*tp).sum(-1)
            def from_tokens(v):
                last=self.model.vision_model.encoder.layers[-1](v,attention_mask=None,causal_attention_mask=None)[0]
                return from_pooled(self.model.vision_model.post_layernorm(last[:,0]))
            def from_normalized(v):
                return scale*(v*tp).sum(-1)
            pooled=vision.pooler_output
            z=F.normalize(self.model.visual_projection(pooled),dim=-1)
            official=from_pooled(pooled)
        return [('pickscore-tokens',vision.hidden_states[-2],from_tokens),
                ('pickscore-pooled',pooled,from_pooled),
                ('pickscore-normalized',z,from_normalized)],official


class ImageReward:
    def __init__(self, root):
        # Load official model files without unrelated CLIP/diffusion training utilities.
        vendor=Path((root/'vendor/path.txt').read_text())/'ImageReward'
        for name,path in [('ImageReward',vendor),('ImageReward.models',vendor/'models'),('ImageReward.models.BLIP',vendor/'models/BLIP')]:
            pkg=types.ModuleType(name);pkg.__path__=[str(path)];sys.modules[name]=pkg
        blip=importlib.import_module('ImageReward.models.BLIP.blip')
        from transformers import BertTokenizer
        def tokenizer():
            tok=BertTokenizer.from_pretrained(root/'models/bert',local_files_only=True)
            tok.add_special_tokens({'bos_token':'[DEC]'})
            tok.add_special_tokens({'additional_special_tokens':['[ENC]']})
            tok.enc_token_id=tok.additional_special_tokens_ids[0]
            return tok
        blip.init_tokenizer=tokenizer
        cls=importlib.import_module('ImageReward.ImageReward').ImageReward
        self.model=cls(med_config=str(root/'models/imagereward/med_config.json'),device='cpu')
        self.weights=root/'models/imagereward/ImageReward.pt'
        state=torch.load(self.weights,map_location='cpu',weights_only=True)
        self.model.load_state_dict(state,strict=True)
        self.model.float().eval().requires_grad_(False)
        self.details=dict(parameters=sum(p.numel() for p in self.model.parameters()),
            text_config=self.model.blip.text_encoder.config.to_dict(),
            image_blocks=len(self.model.blip.visual_encoder.blocks),
            reward_head=str(self.model.mlp), checkpoint_load='strict=True; every weight matched')
        self.coordinates={'imagereward-tokens':'Final normalized BLIP image tokens, CLS plus spatial tokens, before prompt-conditioned text-encoder cross-attention'}

    def extract(self,images,prompts):
        px=torch.stack([self.model.preprocess(im) for im in images])
        text=self.model.blip.tokenizer(prompts,padding='max_length',truncation=True,max_length=35,return_tensors='pt')
        with torch.no_grad():
            tokens=self.model.blip.visual_encoder(px)
        def score(v):
            result=self.model.blip.text_encoder(text.input_ids,attention_mask=text.attention_mask,
                encoder_hidden_states=v,encoder_attention_mask=torch.ones(v.shape[:2],dtype=torch.long),return_dict=True)
            return ((self.model.mlp(result.last_hidden_state[:,0,:])-self.model.mean)/self.model.std).flatten()
        # Independent official differentiable image-to-score entry point.
        with torch.no_grad():
            if not getattr(self,'verified_forward',False):
                official=self.model.score_gard(text.input_ids,text.attention_mask,px).flatten()
                self.verified_forward=True
            else:
                official=score(tokens)
        return [('imagereward-tokens',tokens,score)],official


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--root',type=Path,default=Path('/opt/siglip-attention'))
    p.add_argument('--model',choices=['pickscore','imagereward'],required=True)
    p.add_argument('--anchors',type=int,default=1024)
    p.add_argument('--batch',type=int,default=2)
    a=p.parse_args()
    assert a.anchors%2==0
    torch.set_num_threads(2)
    base=a.root/'pretrained-geometry'
    anchor_path=a.root/'geometry-analysis/best-expanded/anchors.jsonl'
    anchors=[json.loads(s) for s in anchor_path.read_text().splitlines()][:a.anchors]
    assert len(anchors)==a.anchors
    assert len(set(r['prompt'] for r in anchors))==a.anchors//2
    model=(PickScore if a.model=='pickscore' else ImageReward)(base)
    write(base/(a.model+'-architecture.json'),model.details)
    weight_hash=digest(model.weights)
    stores={};diags={};checks={};protocols={}
    started=time.monotonic()
    for start in range(0,len(anchors),a.batch):
        batch=anchors[start:start+a.batch]
        images=[]
        for row in batch:
            with Image.open(a.root/'overnight-data/images'/(row['image']+'.jpg')) as im:
                images.append(im.convert('RGB'))
        variants,official=model.extract(images,[r['prompt'] for r in batch])
        for name,features,score in variants:
            v=features.detach().requires_grad_(True)
            scores=score(v)
            grad=torch.autograd.grad(scores.sum(),v)[0]
            assert torch.isfinite(grad).all()
            delta=float((scores.detach()-official).abs().max())
            if delta>2e-4:
                raise ValueError(f'Official score reconstruction failed: {name} {delta}')
            out=base/f'anchors-{a.anchors}'/name;out.mkdir(parents=True,exist_ok=True)
            if name not in stores:
                d=math.prod(v.shape[1:])
                stores[name]=np.lib.format.open_memmap(out/'gradients.npy',mode='w+',dtype=np.float32,shape=(len(anchors),d))
                diags[name]=[]
                protocols[name]=dict(model=a.model,coordinates=model.coordinates[name],feature_shape=list(v.shape[1:]),ambient_dimension=d,
                    anchor_images=len(anchors),anchor_prompts=len(anchors)//2,anchor_source=str(anchor_path),anchor_file_sha256=digest(anchor_path),
                    anchors='Prefix of the same prompt-balanced observed Pick-a-Pic pairs used for the SigLIP spectrum; both images per prompt',
                    limitations='Not teacher/student generations; no guarantee of exclusion from released models training data; coordinate-dependent sensitivity, not intrinsic image-manifold dimension',
                    matrix='H=mean(grad reward outer grad reward); uncentered, no per-gradient normalization',
                    dtype='float32 forward and gradients; float64 Gram accumulation and eigendecomposition',
                    checkpoint_sha256=weight_hash,revisions=json.load(open(base/'revisions.json')))
                (out/'anchors.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in anchors))
                write(out/'protocol.json',protocols[name])
                # Validate full batch directional derivative and independence of rows.
                fd=gradient_check(score,v,grad)
                isolated=torch.autograd.functional.jacobian(lambda z:score(z)[0],v)
                isolation_error=float(isolated[1:].norm()) if len(v)>1 else 0.
                assert isolation_error<1e-7
                checks[name]=dict(finite_differences=fd,cross_example_gradient_norm=isolation_error,
                    initial_max_official_score_error=delta)
                write(out/'gradient-checks.json',checks[name])
                print('CHECKS',name,json.dumps(checks[name]),flush=True)
            stores[name][start:start+len(batch)]=grad.detach().reshape(len(batch),-1).numpy()
            for j,row in enumerate(batch):
                diags[name].append(dict(**row,score=float(scores[j].detach()),gradient_norm=float(grad[j].norm()),official_score_error=delta))
        if (start+len(batch))%32==0 or start+len(batch)==len(anchors):
            for g in stores.values():g.flush()
            elapsed=time.monotonic()-started
            write(base/(a.model+'-progress.json'),dict(done=start+len(batch),total=len(anchors),seconds=elapsed))
            print('PROGRESS',a.model,start+len(batch),'/',len(anchors),'seconds',round(elapsed,1),flush=True)
    for name,g in stores.items():
        summarize(g,base/f'anchors-{a.anchors}'/name,protocols[name],diags[name],checks[name])
    print('MODEL_DONE',a.model,'seconds',round(time.monotonic()-started,1),flush=True)


if __name__=='__main__':
    main()
