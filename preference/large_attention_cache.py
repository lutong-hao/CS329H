"""Read-only parent token cache plus separately stored, lazily extracted tokens."""
import gc,json,shutil,time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModel,AutoProcessor
from common import image,batches
REV='dd658faac399427308559e2c3ac1e99cbe43845d'
SIGNATURE='ac833b05eb3c2fa1399d544120979ada68dda6800b453b9e15c320fabdd7681c'

class LayeredCache:
    def __init__(self,root,rows,signature,*,extra=None,data=None):
        self.root=root;self.data=data or root/'large-attention-v1/data';self.extra=extra or root/'large-attention-v1/cache'
        self.extra.mkdir(parents=True,exist_ok=True)
        info=json.loads((root/'attention-cache/index.json').read_text())
        assert info['manifest']==SIGNATURE and info['revision']==REV
        self.base={k:np.load(root/'attention-cache'/(k+'.npy'),mmap_mode='r') for k in
                   ['image','text','mask','image_pooled','text_pooled','image_done','text_done']}
        assert self.base['image_done'].all() and self.base['text_done'].all()
        self.old={kind:{key:i for i,key in enumerate(info[kind+'s'])} for kind in ['image','text']}
        keys={'text':sorted({r['prompt'] for r in rows}-self.old['text'].keys()),
              'image':sorted({k for r in rows for k in r['images']}-self.old['image'].keys())}
        meta=dict(manifest=signature,revision=REV,keys=keys,parent_manifest=SIGNATURE)
        path=self.extra/'index.json'
        if path.exists():assert json.loads(path.read_text())==meta
        else:path.write_text(json.dumps(meta))
        self.new={kind:{key:i for i,key in enumerate(keys[kind])} for kind in keys}
        pending={}
        for kind in keys:
            done_path=self.extra/(kind+'_done.npy')
            pending[kind]=len(keys[kind])-int(np.load(done_path,mmap_mode='r').sum()) if done_path.exists() else len(keys[kind])
        needed=sum(pending[k]*(1152*((576 if k=='image' else 64)+1)*2+(64 if k=='text' else 0)+1) for k in pending)
        free=shutil.disk_usage(self.extra).free
        if free<needed+5*1024**3:
            raise RuntimeError(f'Insufficient cache storage: need {needed/1024**3:.1f} GiB plus 5 GiB reserve; free {free/1024**3:.1f} GiB')
        self.arrays={}
        for kind in ['image','text']:
            n=len(keys[kind]);length=576 if kind=='image' else 64
            shapes={kind:(n,length,1152),kind+'_pooled':(n,1152),kind+'_done':(n,)}
            if kind=='text':shapes['mask']=(n,64)
            for name,shape in shapes.items():
                dest=self.extra/(name+'.npy');dtype=np.uint8 if name=='mask' or name.endswith('_done') else np.float16
                if dest.exists():
                    arr=np.load(dest,mmap_mode='r+');assert arr.shape==shape
                else:
                    arr=np.lib.format.open_memmap(dest,mode='w+',dtype=dtype,shape=shape)
                    if name.endswith('_done'):arr[:]=0;arr.flush()
                self.arrays[name]=arr
        self.scale=json.loads((root/'attention-cache/scale.json').read_text())['native_scale']
        self.encoder=None;self.processor=None

    @torch.inference_mode()
    def ensure(self,rows,*,deadline=None):
        pending={kind:[k for k in sorted(values) if k in self.new[kind] and not self.arrays[kind+'_done'][self.new[kind][k]]]
                 for kind,values in [('text',{r['prompt'] for r in rows}),('image',{k for r in rows for k in r['images']})]}
        if not any(pending.values()):return
        if self.encoder is None:
            self.encoder=AutoModel.from_pretrained(self.root/'model',local_files_only=True).eval().requires_grad_(False).bfloat16()
            self.processor=AutoProcessor.from_pretrained(self.root/'model',local_files_only=True,use_fast=False)
            assert float(self.encoder.logit_scale.exp().float())==self.scale
        for kind,values in pending.items():
            started=time.monotonic();completed=0
            for group in batches(values,16):
                if deadline is not None and time.time()>=deadline-180:
                    raise TimeoutError('Feature extraction reached bounded deadline; committed cache rows are resumable')
                ix=[self.new[kind][k] for k in group]
                if kind=='text':
                    inputs=self.processor(text=group,padding='max_length',truncation=True,max_length=64,return_attention_mask=True,return_tensors='pt')
                    out=self.encoder.text_model(input_ids=inputs['input_ids'])
                    self.arrays['mask'][ix]=inputs['attention_mask'].numpy();self.arrays['mask'].flush()
                else:
                    inputs=self.processor(images=[image(self.data,k) for k in group],return_tensors='pt')
                    out=self.encoder.vision_model(pixel_values=inputs['pixel_values'].bfloat16())
                assert torch.isfinite(out.last_hidden_state).all() and torch.isfinite(out.pooler_output).all()
                self.arrays[kind][ix]=out.last_hidden_state.float().half().numpy()
                self.arrays[kind+'_pooled'][ix]=F.normalize(out.pooler_output.float(),dim=-1).half().numpy()
                self.arrays[kind].flush();self.arrays[kind+'_pooled'].flush()
                self.arrays[kind+'_done'][ix]=1;self.arrays[kind+'_done'].flush()
                completed+=len(group)
                if completed%128==0 or completed==len(values):
                    progress=dict(kind=kind,completed_this_session=completed,pending_at_start=len(values),
                        seconds=time.monotonic()-started,total=self.progress(),utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()))
                    stage=self.extra/'progress.tmp';stage.write_text(json.dumps(progress,indent=2));stage.replace(self.extra/'progress.json')
                    print('FROZEN_CACHE_PROGRESS',json.dumps(progress),flush=True)

    def release_encoder(self):
        self.encoder=None;self.processor=None;gc.collect()

    def take(self,name,keys):
        kind='text' if name=='mask' or name.startswith('text') else 'image'
        result=[]
        for key in keys:
            if key in self.old[kind]:arr=self.base;idx=self.old[kind][key]
            else:arr=self.arrays;idx=self.new[kind][key]
            assert arr[kind+'_done'][idx]
            result.append(np.array(arr[name][idx],copy=True))
        return torch.from_numpy(np.stack(result)).float()

    def batch(self,rows):
        text=[r['prompt'] for r in rows]*2
        visual=[r['images'][j] for j in (0,1) for r in rows]
        native=self.scale*(self.take('text_pooled',text)*self.take('image_pooled',visual)).sum(-1)
        return self.take('text',text),self.take('mask',text).bool(),self.take('image',visual),native,torch.tensor([r['label'] for r in rows],dtype=torch.float32)

    def progress(self):return {kind:dict(done=int(self.arrays[kind+'_done'].sum()),total=len(self.new[kind])) for kind in ['text','image']}
