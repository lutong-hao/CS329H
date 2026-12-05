"""Independent CPU workers extract new frozen features into resumable cache shards.

Existing feature caches are read only. Run only after the materialized dataset
audit succeeds, and benchmark worker/thread counts before a large launch.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

from plan_random_expansion import write_json

REV = 'dd658faac399427308559e2c3ac1e99cbe43845d'


def work(a):
    import numpy as np
    import torch
    import torch.nn.functional as F
    from transformers import AutoModel, AutoProcessor
    from common import image
    torch.set_num_threads(a.threads)
    spec = json.loads((a.out/'index.json').read_text())
    dest = a.out / f'worker-{a.worker:03d}'
    dest.mkdir(exist_ok=True)
    keys = {k: v[a.worker::a.workers] for k,v in spec['keys'].items()}
    worker_spec = dict(keys=keys, manifest=spec['manifest'], revision=REV, worker=a.worker, workers=a.workers)
    if (dest/'index.json').exists():
        assert json.loads((dest/'index.json').read_text()) == worker_spec
    else:
        write_json(dest/'index.json', worker_spec)
    encoder = AutoModel.from_pretrained(a.root/'model', local_files_only=True).eval().requires_grad_(False).bfloat16()
    processor = AutoProcessor.from_pretrained(a.root/'model', local_files_only=True, use_fast=False)
    write_json(dest/'scale.json', dict(native_scale=float(encoder.logit_scale.exp().float())))
    with torch.inference_mode():
        for kind, values in keys.items():
            if not values:
                continue
            n=len(values); length=576 if kind=='image' else 64
            shapes={kind:(n,length,1152),kind+'_pooled':(n,1152),kind+'_done':(n,)}
            if kind=='text': shapes['mask']=(n,64)
            arrays={}
            for name,shape in shapes.items():
                path=dest/(name+'.npy');dtype=np.uint8 if name=='mask' or name.endswith('_done') else np.float16
                if path.exists():
                    arr=np.load(path,mmap_mode='r+');assert arr.shape==shape and arr.dtype==dtype
                else:
                    arr=np.lib.format.open_memmap(path,mode='w+',dtype=dtype,shape=shape)
                    if name.endswith('_done'): arr[:]=0;arr.flush()
                arrays[name]=arr
            pending=np.flatnonzero(arrays[kind+'_done']==0).tolist();started=time.monotonic();count=0
            for offset in range(0,len(pending),a.batch):
                if time.time()>=a.deadline-120:
                    return 3
                ix=pending[offset:offset+a.batch];group=[values[i] for i in ix]
                if kind=='image':
                    inputs=processor(images=[image(a.data,k) for k in group],return_tensors='pt')
                    out=encoder.vision_model(pixel_values=inputs['pixel_values'].bfloat16())
                else:
                    inputs=processor(text=group,padding='max_length',truncation=True,max_length=64,return_attention_mask=True,return_tensors='pt')
                    out=encoder.text_model(input_ids=inputs['input_ids'])
                    arrays['mask'][ix]=inputs['attention_mask'].numpy();arrays['mask'].flush()
                assert out.last_hidden_state.shape[1:]==(length,1152)
                assert torch.isfinite(out.last_hidden_state).all() and torch.isfinite(out.pooler_output).all()
                arrays[kind][ix]=out.last_hidden_state.float().half().numpy()
                arrays[kind+'_pooled'][ix]=F.normalize(out.pooler_output.float(),dim=-1).half().numpy()
                arrays[kind].flush();arrays[kind+'_pooled'].flush()
                arrays[kind+'_done'][ix]=1;arrays[kind+'_done'].flush()
                count+=len(ix)
                if count%128==0 or count==len(pending):
                    write_json(dest/'progress.json',dict(kind=kind,done=int(arrays[kind+'_done'].sum()),total=n,
                               session_items=count,seconds=time.monotonic()-started))
            assert arrays[kind+'_done'].all()
            write_json(dest/(kind+'-summary.json'), dict(items=count, start_monotonic=started,
                       end_monotonic=time.monotonic(), seconds=time.monotonic()-started))
    write_json(dest/'complete.json',dict(manifest=spec['manifest'],revision=REV))
    return 0


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=Path('/opt/siglip-attention'))
    p.add_argument('--data',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--workers',type=int,default=10)
    p.add_argument('--threads',type=int,default=8)
    p.add_argument('--batch',type=int,default=16)
    p.add_argument('--deadline',type=float,required=True)
    p.add_argument('--worker',type=int)
    a=p.parse_args()
    assert a.workers>0 and a.threads>0 and a.batch>0
    if a.worker is not None:
        assert 0<=a.worker<a.workers
        return work(a)
    assert a.workers*a.threads<=os.cpu_count(), 'Worker threads exceed available vCPUs'
    import numpy as np
    audit=json.loads((a.data/'audit.json').read_text())
    raw=(a.data/'manifest.jsonl').read_bytes();signature=hashlib.sha256(raw).hexdigest()
    assert signature==audit['manifest'] and audit['pixel_and_uid_and_prompt_disjoint']
    rows=[json.loads(l) for l in raw.splitlines()]
    known={'image':set(),'text':set()}
    parents=[a.root/'attention-cache',a.root/'large-frozen-60k-v1/cache']
    for folder in parents:
        info=json.loads((folder/'index.json').read_text());assert info['revision']==REV
        for kind in known:
            done=np.load(folder/(kind+'_done.npy'),mmap_mode='r');assert done.all()
            values=info['keys'][kind] if 'keys' in info else info[kind+'s']
            known[kind].update(values)
    keys=dict(text=sorted({r['prompt'] for r in rows}-known['text']),
              image=sorted({v for r in rows for v in r['images']}-known['image']))
    spec=dict(manifest=signature,revision=REV,keys=keys,parents=list(map(str,parents)),workers=a.workers,
              dtype='float16',format='independent strided cache shards; parent caches unchanged')
    a.out.mkdir(parents=True,exist_ok=True)
    path=a.out/'index.json'
    if path.exists(): assert json.loads(path.read_text())==spec
    else:
        needed=len(keys['image'])*1329409+len(keys['text'])*149825
        assert shutil.disk_usage(a.out).free>needed+10*2**30, 'Insufficient disk space for full feature cache'
        write_json(path,spec)
    processes=[];logs=[]
    try:
        for i in range(a.workers):
            log=(a.out/f'worker-{i:03d}.log').open('a');logs.append(log)
            env=dict(os.environ,OMP_NUM_THREADS=str(a.threads),MKL_NUM_THREADS=str(a.threads),OPENBLAS_NUM_THREADS='1',TOKENIZERS_PARALLELISM='false')
            processes.append(subprocess.Popen([sys.executable,__file__,*sys.argv[1:],'--worker',str(i)],stdout=log,stderr=subprocess.STDOUT,env=env))
        while any(p.poll() is None for p in processes):
            if any(p.poll() not in (None,0) for p in processes) or time.time()>=a.deadline-60:
                for proc in processes:
                    if proc.poll() is None: proc.terminate()
                break
            time.sleep(5)
        codes=[proc.wait(timeout=60) for proc in processes]
        write_json(a.out/'status.json',dict(complete=all(c==0 for c in codes),exit_codes=codes,manifest=signature))
        return 0 if all(c==0 for c in codes) else 3
    finally:
        for proc in processes:
            if proc.poll() is None: proc.kill();proc.wait()
        for log in logs:log.close()


if __name__=='__main__':
    sys.exit(main())
