"""Inference for the archived SigLIP judges on the fixed shared holdout."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import time
import unicodedata

from PIL import Image, ImageOps
import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoProcessor

from score_validation_unique import load_head
from siglip_lora import install


def read_image(path):
    with Image.open(path) as original:
        return ImageOps.exif_transpose(original).convert('RGB')


def prompt(text):
    return ' '.join(unicodedata.normalize('NFKC',text).split())


@torch.inference_mode()
def run():
    parser=argparse.ArgumentParser()
    parser.add_argument('--spec',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args()
    torch.set_num_threads(8)
    base=Path('holdout')
    dataset=base/'manifest.jsonl'
    selection=json.loads((base/'selection.json').read_text())
    data=dataset.read_bytes()
    assert hashlib.sha256(data).hexdigest()==selection['manifest_sha256']
    rows=[json.loads(line) for line in data.splitlines()]
    assert len(rows)==selection['rows']
    spec=json.loads(args.spec.read_text())
    heads={}
    provenance={}
    adapters=None
    for name,item in spec['heads'].items():
        heads[name],provenance[name],state=load_head(item)
        if state is not None:
            assert len(spec['heads'])==1
            adapters=state
    native_name='SigLIP similarity'
    names=set(heads)|({native_name} if adapters is None else set())
    args.out.mkdir(exist_ok=True)
    output=args.out/'predictions.jsonl'
    predictions=[]
    if output.exists():
        for line in output.read_text().splitlines():
            predictions.append(json.loads(line))
        for record,row in zip(predictions,rows):
            assert record['ranking_id']==row['ranking_id'] and set(record['margins'])==names
        assert len(predictions)<=len(rows)
    print('SCORING',list(heads),'resuming',len(predictions),flush=True)
    if len(predictions)<len(rows):
        source='/opt/siglip-attention/model'
        model=AutoModel.from_pretrained(source,local_files_only=True).eval().bfloat16()
        processor=AutoProcessor.from_pretrained(source,local_files_only=True,use_fast=False)
        if adapters is not None:
            info=install(model,adapters[0])
            missing,extra=model.load_state_dict(adapters[1],strict=False)
            assert not extra and not any('lora_' in name for name in missing)
            model.eval().requires_grad_(False)
            provenance[next(iter(heads))]['adapter_parameters']=info['trainable_parameters']
        scale=float(model.logit_scale.exp().float())
        start=time.monotonic()
        batch=8
        with output.open('a') as stream:
            for j in range(len(predictions),len(rows),batch):
                group=rows[j:j+batch]
                texts=[prompt(r['caption']) for r in group]
                images=[read_image(r['path_'+s]) for s in ('a','b') for r in group]
                text=processor(text=texts,padding='max_length',truncation=True,max_length=64,
                               return_attention_mask=True,return_tensors='pt')
                px=processor(images=images,return_tensors='pt')['pixel_values'].bfloat16()
                with torch.autocast('cpu',dtype=torch.bfloat16,enabled=adapters is not None):
                    t=model.text_model(input_ids=text['input_ids'])
                    v=model.vision_model(pixel_values=px)
                tt=t.last_hidden_state.repeat(2,1,1)
                vv=v.last_hidden_state
                tp=F.normalize(t.pooler_output.float(),dim=-1).repeat(2,1)
                vp=F.normalize(v.pooler_output.float(),dim=-1)
                if adapters is None:
                    tt,vv,tp,vp=[x.float().half().float() for x in (tt,vv,tp,vp)]
                native=scale*(tp*vp).sum(-1)
                inputs=(tt,text['attention_mask'].bool().repeat(2,1),vv,native)
                scores={native_name:native} if adapters is None else {}
                with torch.autocast('cpu',dtype=torch.bfloat16):
                    for name,head in heads.items():
                        scores[name]=head(*inputs)
                margins={}
                for name,values in scores.items():
                    assert torch.isfinite(values).all()
                    left,right=values.float().chunk(2)
                    margins[name]=(left-right).tolist()
                shifted=[]
                for i,row in enumerate(group):
                    shifted.append(dict(ranking_id=row['ranking_id'],label=row['label'],margins={name:v[i] for name,v in margins.items()}))
                stream.write(''.join(json.dumps(record)+'\n' for record in shifted))
                stream.flush()
                os.fsync(stream.fileno())
                predictions.extend(shifted)
                if len(predictions)%64==0 or len(predictions)==len(rows):
                    print('SCORED',len(predictions),len(rows),round(time.monotonic()-start,1),flush=True)
    assert len(predictions)==len(rows)
    report=dict(selection=selection,models={})
    for name in sorted(names):
        result=provenance.get(name,{})
        n_correct=sum((row['margins'][name]>0)==row['label'] for row in predictions)
        report['models'][name]=dict(result,correct=n_correct,pairs=len(rows),accuracy=n_correct/len(rows),
                                    tied_scores=sum(row['margins'][name]==0 for row in predictions))
    stage=args.out/'report.tmp'
    stage.write_text(json.dumps(report,indent=2)+'\n')
    stage.replace(args.out/'report.json')
    print('COMPLETE',len(rows),flush=True)


if __name__=='__main__':
    run()
