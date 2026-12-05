"""Fixed-checkpoint HPDv3 versus Pick-a-Pic reward-gradient geometry."""
import argparse
import copy
import json
import math
import time
from pathlib import Path

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoProcessor

from attention import AttentionReward, CONFIG, REV, SIGNATURE
from pretrained_geometry import PickScore, digest, gradient_check, spectrum, summarize, write


class Attention:
    def __init__(self, root):
        self.weights = root/'geometry-analysis/source-best.pt'
        checkpoint = torch.load(self.weights, map_location='cpu', weights_only=True)
        assert checkpoint['manifest'] == SIGNATURE and checkpoint['revision'] == REV
        assert checkpoint['settings']['config'] == CONFIG
        self.head = AttentionReward().eval().requires_grad_(False)
        self.head.load_state_dict(checkpoint['head'], strict=True)
        self.model = AutoModel.from_pretrained(root/'model', local_files_only=True).eval().requires_grad_(False)
        self.pool = copy.deepcopy(self.model.vision_model.head).float()
        self.model.bfloat16()
        self.scale = float(self.model.logit_scale.exp().float())
        self.processor = AutoProcessor.from_pretrained(root/'model', local_files_only=True)
        self.coordinates = {'attention-tokens': 'Post-layernorm SigLIP patch tokens; full attention head plus frozen MAP pooling and native-score branch'}

    def extract(self, images, prompts):
        with torch.no_grad():
            text = self.processor(text=prompts, padding='max_length', truncation=True, max_length=64,
                                  return_attention_mask=True, return_tensors='pt')
            encoded = self.model.text_model(input_ids=text['input_ids'])
            t = encoded.last_hidden_state.float().half().float()
            tp = F.normalize(encoded.pooler_output.float(), dim=-1).half().float()
            px = self.processor(images=images, return_tensors='pt')['pixel_values'].bfloat16()
            v = self.model.vision_model(pixel_values=px).last_hidden_state.float().half().float()
        def score(features):
            native = self.scale*(F.normalize(self.pool(features), dim=-1)*tp).sum(-1)
            return self.head(t, text['attention_mask'].bool(), features, native)
        return [('attention-tokens', v, score)], None


def transfer(old, new, out):
    """Exact blockwise Gram and cross-Gram; never allocate a feature covariance."""
    n = len(new); a = torch.zeros(n,n,dtype=torch.float64); b=a.clone(); c=a.clone()
    assert old.shape[0] >= n and old.shape[1] == new.shape[1]
    for start in range(0,new.shape[1],4096):
        x=torch.from_numpy(np.array(old[:n,start:start+4096],copy=True)).double()
        y=torch.from_numpy(np.array(new[:,start:start+4096],copy=True)).double()
        a += x@x.T/n; b += y@y.T/n; c += x@y.T/n
    def retained(source, target, cross):
        val,vec=torch.linalg.eigh(source); val=val.flip(0);vec=vec.flip(1)
        keep=val>val[0]*1e-10; val=val[keep];vec=vec[:,keep]
        energy=((vec.T@cross).square().sum(1)/val).cumsum(0)/torch.trace(target)
        assert float(energy[-1]) <= 1.00001
        return {str(k):float(energy[k-1]) for k in (1,8,16,32,64,128,256,n) if k<=len(energy)}
    sa,sb=spectrum(a),spectrum(b)
    result=dict(pickapic_spectrum=sa,hpdv3_spectrum=sb,
        pickapic_basis_captures_hpdv3=retained(a,b,c),
        hpdv3_basis_captures_pickapic=retained(b,a,c.T),
        trace_ratio_hpdv3_over_pickapic=float(torch.trace(b)/torch.trace(a)),
        anchors_per_dataset=n, limitations='Basis fit on all source anchors, evaluated on the other dataset; model training overlap not excluded')
    half=(n//4)*2
    result['matched_holdout_transfer']=dict(basis_images=half,evaluation_images=n-half,
        pickapic_to_hpdv3=retained(a[:half,:half],b[half:,half:],c[:half,half:]),
        hpdv3_to_hpdv3=retained(b[:half,:half],b[half:,half:],b[:half,half:]),
        hpdv3_to_pickapic=retained(b[:half,:half],a[half:,half:],c.T[:half,half:]),
        pickapic_to_pickapic=retained(a[:half,:half],a[half:,half:],a[:half,half:]))
    write(out/'dataset-comparison.json',result)
    print('TRANSFER_DONE',out.name,flush=True)


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--root',type=Path,default=Path('/opt/siglip-attention'))
    p.add_argument('--model',choices=['attention','pickscore'],required=True)
    p.add_argument('--anchors',type=int,default=512)
    p.add_argument('--batch',type=int,default=8)
    p.add_argument('--smoke',action='store_true')
    args=p.parse_args();torch.set_num_threads(2)
    root=args.root; base=root/'hpdv3-geometry'
    assert (base/'data-complete').exists()
    anchors=[json.loads(s) for s in (base/'anchors.jsonl').read_text().splitlines()][:args.anchors]
    if args.smoke: anchors=anchors[:4]
    n=len(anchors);assert n%2==0 and len({x['prompt'] for x in anchors})==n//2
    model=Attention(root) if args.model=='attention' else PickScore(root/'pretrained-geometry')
    weight_hash=digest(model.weights)
    pick_anchors=[json.loads(s) for s in (root/'geometry-analysis/best-expanded/anchors.jsonl').read_text().splitlines()][:n]
    if args.model=='pickscore':
        other=[json.loads(s) for s in (root/'pretrained-geometry/anchors-1024/pickscore-tokens/anchors.jsonl').read_text().splitlines()][:n]
        assert other==pick_anchors, 'Pick-a-Pic baselines must use identical anchors'
    limit=64 if args.model=='attention' else 77
    lengths=[len(model.processor.tokenizer.encode(r['prompt'],truncation=False)) for r in anchors]
    old_lengths=[len(model.processor.tokenizer.encode(r['prompt'],truncation=False)) for r in pick_anchors]
    write(base/(args.model+'-prompt-lengths.json'),dict(limit=limit,
        hpdv3=dict(prompts=n//2,truncated=sum(x>limit for x in lengths[::2]),token_counts=lengths[::2]),
        pickapic=dict(prompts=n//2,truncated=sum(x>limit for x in old_lengths[::2]),token_counts=old_lengths[::2])))
    stores={}; diags={};checks={};protocols={};start_time=time.monotonic()
    for start in range(0,n,args.batch):
        batch=anchors[start:start+args.batch];images=[]
        for row in batch:
            with Image.open(base/row['image']) as im: images.append(im.convert('RGB'))
        variants,official=model.extract(images,[r['prompt'] for r in batch])
        for name,features,score in variants:
            out=base/('smoke' if args.smoke else 'results')/name;out.mkdir(parents=True,exist_ok=True)
            v=features.detach().requires_grad_(True);scores=score(v)
            grad=torch.autograd.grad(scores.sum(),v)[0]
            assert torch.isfinite(grad).all()
            if official is not None: assert float((scores.detach()-official).abs().max())<2e-4
            if name not in stores:
                stores[name]=np.lib.format.open_memmap(out/'gradients.npy',mode='w+',dtype=np.float32,shape=(n,math.prod(v.shape[1:])))
                diags[name]=[]
                checks[name]=dict(finite_differences=gradient_check(score,v,grad))
                isolated=torch.autograd.functional.jacobian(lambda z:score(z)[0],v)
                checks[name]['cross_example_gradient_norm']=float(isolated[1:].norm())
                assert checks[name]['cross_example_gradient_norm']<1e-7
                protocols[name]=dict(model=args.model,coordinates=model.coordinates[name],feature_shape=list(v.shape[1:]),
                    checkpoint_sha256=weight_hash,anchor_images=n,anchor_prompts=n//2,
                    batch_size=args.batch,
                    data_protocol=json.loads((base/'data-protocol.json').read_text()),
                    precision='FP32 reward derivatives; SigLIP BF16 encoder output rounded through FP16, same as original cache; PickScore FP32 throughout',
                    matrix='Uncentered mean of raw scalar-reward gradient outer products; no per-gradient normalization',
                    anchor_file_sha256=digest(base/'anchors.jsonl'))
                (out/'anchors.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in anchors))
                write(out/'gradient-checks.json',checks[name]);write(out/'protocol.json',protocols[name])
                print('GRADIENT_CHECKS_PASS',name,flush=True)
            stores[name][start:start+len(batch)]=grad.detach().reshape(len(batch),-1).numpy()
            for j,row in enumerate(batch): diags[name].append(dict(**row,score=float(scores[j].detach()),gradient_norm=float(grad[j].norm())))
        if (start+len(batch))%32==0 or start+len(batch)==n:
            for g in stores.values():g.flush()
            print('GRADIENTS',args.model,start+len(batch),n,'seconds',round(time.monotonic()-start_time,1),flush=True)
    for name,g in stores.items():
        out=base/('smoke' if args.smoke else 'results')/name
        summarize(g,out,protocols[name],diags[name],checks[name])
        paired=[(diags[name][i]['score'],diags[name][i+1]['score']) for i in range(0,n,2)]
        write(out/'sample-accuracy.json',dict(pairs=len(paired),accuracy=sum(1 if a>b else .5 if a==b else 0 for a,b in paired)/len(paired),
            note='Exploratory sampled pairs, not the full official benchmark; path1 is preferred'))
        if not args.smoke:
            old_path=(root/'geometry-analysis/best-expanded/gradients.npy' if name=='attention-tokens'
                      else root/f'pretrained-geometry/anchors-1024/{name}/gradients.npy')
            previous=json.loads((old_path.parent/'report.json').read_text())['protocol']
            assert previous['checkpoint_sha256']==weight_hash
            old=np.load(old_path,mmap_mode='r')
            transfer(old,g,out)
            (out/'pickapic-anchors.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in pick_anchors))
        gram=torch.from_numpy(np.load(out/'gram.npy'))
        subsets={}
        for group in ['real_images','generated','untruncated_prompt','truncated_prompt']:
            if group in ['real_images','generated']:
                ids=[i for i,r in enumerate(anchors) if (r['generator']=='real_images')==(group=='real_images')]
            else:
                ids=[i for i,length in enumerate(lengths) if (length>limit)==(group=='truncated_prompt')]
            if ids:
                sub=gram[ids][:,ids]*n/len(ids)
                subsets[group]=dict(images=len(ids),spectrum=spectrum(sub))
        write(out/'source-subgroups.json',subsets)
    print('MODEL_COMPLETE',args.model,'seconds',round(time.monotonic()-start_time,1),flush=True)


if __name__=='__main__': main()
