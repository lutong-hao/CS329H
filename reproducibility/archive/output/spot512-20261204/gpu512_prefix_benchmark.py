"""Measure batching of the frozen prefix only; suffix/replay stay single-image."""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import json,time,gc
from pathlib import Path
import torch
from distillation.config import Config
from distillation.models import StudentSampler,PickScoreFeatures
from distillation.numerics import strict_numerics
def main():
 cache=Path('/opt/cs329h/results/spot512');out=Path('/opt/cs329h/results/prefix-benchmark.json')
 bank=torch.load(cache/'conditioning.pt',map_location='cpu',weights_only=False);cfg=Config(**bank['config'])
 torch.manual_seed(329);torch.set_num_threads(4);rows=[]
 with strict_numerics(True),torch.no_grad():
  torch.use_deterministic_algorithms(True,warn_only=False)
  s=StudentSampler(cfg,trainable=True);reward=PickScoreFeatures(cfg)
  for p,p0 in zip(s.parameters(),bank['initial_parameters']):p.copy_(p0);p.requires_grad_(False)
  s.pipe.text_encoder.to('cpu');pid=next(p['prompt_id'] for p in bank['prompts'] if p['split']=='train')
  records=[torch.load(cache/'cache'/str(pid)/f'{j:03d}.pt',map_location='cpu',weights_only=False) for j in range(4)]
  c=bank['conditions'][pid].cuda()
  warmup=s.freeze_prefix(s.noise(records[0]['seed']),c,2);del warmup;torch.cuda.synchronize()
  for size in [1,2,4]:
   torch.cuda.empty_cache();torch.cuda.reset_peak_memory_stats();torch.cuda.synchronize();tick=time.monotonic()
   prefixes=[]
   try:
    for offset in range(0,4,size):
     noise=torch.cat([s.noise(r['seed']) for r in records[offset:offset+size]])
     condition=torch.cat([c[:1].repeat(size,1,1),c[1:].repeat(size,1,1)])
     prefix=s.freeze_prefix(noise,condition,2);prefixes.extend(prefix.cpu().split(1));del prefix,noise,condition
    torch.cuda.synchronize();elapsed=time.monotonic()-tick
    diffs=[float((p-r['prefix']).abs().max()) for p,r in zip(prefixes,records)]
    feature_errors=[]
    for prefix,r in zip(prefixes,records):
     im=s.sample(s.noise(r['seed']),c,2,checkpointing=False,prefix=prefix.cuda())
     f=reward.encode_images(im,checkpointing=False);feature_errors.append(float((f.cpu()-r['feature']).abs().max()));del im,f
    rows.append({'batch_size':size,'prefix_seconds_per_image':elapsed/4,'prefix_max_abs_error':max(diffs),
        'feature_max_abs_error':max(feature_errors),'peak_allocated_bytes':torch.cuda.max_memory_allocated(),'ok':True})
   except torch.cuda.OutOfMemoryError:
    rows.append({'batch_size':size,'ok':False,'error':'CUDA out of memory'})
    for name in ['prefix','noise','condition','im','f']:
     if name in locals():del locals()[name]
    gc.collect();torch.cuda.empty_cache()
   out.write_text(json.dumps({'measurements':rows,'scope':'Original prefix only; single-image suffix and reward encoding retained. Exact cached prefixes keep subsequent gated gradients well-defined.'},indent=2))
   print(json.dumps(rows[-1]),flush=True)
if __name__=='__main__':main()
