"""Evaluate Rae's published heads on the exact shared holdout manifest."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

import torch

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
RAE=ROOT/'output/preference/rae-pickapic-validation'
sys.path.insert(0,str(RAE))

from clip import ClipEncoder
from model import build_head


@torch.inference_mode()
def run():
    ap=argparse.ArgumentParser()
    ap.add_argument('--holdout',type=Path,required=True)
    ap.add_argument('--images-dir',type=Path,required=True)
    args=ap.parse_args()
    pool=args.holdout
    data=(pool/'manifest.jsonl').read_bytes()
    selection=json.loads((pool/'selection.json').read_text())
    assert hashlib.sha256(data).hexdigest()==selection['manifest_sha256']
    rows=[json.loads(line) for line in data.splitlines()]
    assert len(rows)==selection['rows']
    torch.set_num_threads(8)
    checkpoint_dir=RAE/'checkpoints'
    heads={}
    provenance={}
    clip=None
    for line in (checkpoint_dir/'SHA256SUMS').read_text().splitlines():
        digest,relative=line.split()
        location=checkpoint_dir/relative
        assert hashlib.sha256(location.read_bytes()).hexdigest()==digest
        state=torch.load(location,map_location='cpu',weights_only=True)
        assert clip is None or clip==state['clip']
        clip=state['clip']
        head=build_head(dim=state['dim'],**state['spec'])
        head.load_state_dict(state['state_dict'],strict=True)
        heads[relative]=head.eval()
        provenance[relative]=dict(checkpoint_sha256=digest,parameters=sum(p.numel() for p in head.parameters()))
    assert len(heads)==6
    heads['CLIP-L similarity']=build_head('clip_score',dim=768).eval()
    device=torch.device('mps' if torch.backends.mps.is_available() else 'cpu')
    print('SCORING',device,len(rows),flush=True)
    encoder=ClipEncoder(clip['model'],clip['pretrained'],device,batch_size=32)
    result_path=pool/'rae-predictions.jsonl'
    records=[]
    start=time.monotonic()
    with result_path.open('w') as stream:
        for offset in range(0,len(rows),16):
            group=rows[offset:offset+16]
            image=torch.from_numpy(encoder.encode_jpegs([
                (args.images_dir/row['path_'+slot]).read_bytes() for slot in ('a','b') for row in group])).float()
            text=torch.from_numpy(encoder.encode_texts([row['caption'] for row in group])).float().repeat(2,1)
            margins={}
            for name,head in heads.items():
                a,b=head(image,text).chunk(2)
                values=a-b
                assert torch.isfinite(values).all()
                margins[name]=values.tolist()
            for i,row in enumerate(group):
                item=dict(ranking_id=row['ranking_id'],label=row['label'],margins={k:v[i] for k,v in margins.items()})
                records.append(item)
                stream.write(json.dumps(item)+'\n')
            stream.flush()
            if len(records)%64==0 or len(records)==len(rows):
                print('SCORED',len(records),len(rows),round(time.monotonic()-start,1),flush=True)
    scores={}
    for name in heads:
        correct=sum((row['margins'][name]>0)==row['label'] for row in records)
        scores[name]=dict(provenance.get(name,{}),correct=correct,pairs=len(rows),
                          accuracy=correct/len(rows),tied_scores=sum(row['margins'][name]==0 for row in records))
    stage=pool/'rae-report.tmp'
    stage.write_text(json.dumps(dict(selection=selection,device=str(device),models=scores),indent=2)+'\n')
    stage.replace(pool/'rae-report.json')
    print('COMPLETE',len(rows),flush=True)


if __name__=='__main__':
    run()
