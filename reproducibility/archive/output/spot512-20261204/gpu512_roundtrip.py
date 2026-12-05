"""Verify exported gated adapter reproduces the saved training tensors."""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import argparse,gc,json,time
from pathlib import Path
import torch
from distillation.config import Config
from distillation.models import StudentSampler,PickScoreFeatures
from distillation.numerics import strict_numerics

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--directory',required=True);ap.add_argument('--output',required=True)
 ap.add_argument('--cache',default='/opt/cs329h/results/spot512');a=ap.parse_args()
 directory=Path(a.directory);cache=Path(a.cache);start=time.monotonic()
 bank=torch.load(cache/'conditioning.pt',map_location='cpu',weights_only=False)
 state=torch.load(directory/'checkpoint.pt',map_location='cpu',weights_only=False)
 policy=json.loads((directory/'adapter/inference-policy.json').read_text());steps=len(policy['adapter_active_steps'])
 assert policy['adapter_active_steps']==list(range(10-steps,10))
 cfg=Config(**state['config']);torch.manual_seed(329);torch.set_num_threads(4)
 with strict_numerics(True),torch.no_grad():
  torch.use_deterministic_algorithms(True,warn_only=False)
  sampler=StudentSampler(cfg,trainable=True);reward=PickScoreFeatures(cfg);params=sampler.parameters()
  names=[name for name,p in sampler.pipe.unet.named_parameters() if p.requires_grad]
  assert names==bank['parameter_names'];assert len(params)==len(state['parameters'])
  for p,q in zip(params,state['parameters']):assert p.shape==q.shape;p.copy_(q);p.requires_grad_(False)
  sampler.pipe.text_encoder.to('cpu');pid=next(p['prompt_id'] for p in bank['prompts'] if p['split']=='train')
  records=[torch.load(cache/'cache'/str(pid)/f'{j:03d}.pt',map_location='cpu',weights_only=False) for j in range(2)]
  def render(s,r):
   prefix=r['prefix' if steps==2 else 'prefix4'].cuda() if steps<10 else None
   image=s.sample(s.noise(r['seed']),bank['conditions'][pid].cuda(),steps if prefix is not None else 0,checkpointing=False,prefix=prefix)
   feature=reward.encode_images(image,checkpointing=False)
   return image.cpu(),feature.cpu()
  expected=[render(sampler,r) for r in records]
  del sampler,params,p;gc.collect();torch.cuda.empty_cache()
  loaded=StudentSampler(cfg,trainable=False);loaded.load_adapter(directory/'adapter');loaded.pipe.unet.requires_grad_(False);loaded.pipe.text_encoder.to('cpu')
  rows=[]
  for r,(expected_image,expected_feature) in zip(records,expected):
   actual_image,actual_feature=render(loaded,r)
   rows.append({'seed':r['seed'],'image_max_abs_error':float((actual_image-expected_image).abs().max()),
      'feature_max_abs_error':float((actual_feature-expected_feature).abs().max()),
      'trained_feature_change_from_base':float((expected_feature-r['feature']).norm())})
  passed=all(r['image_max_abs_error']<=1e-6 and r['feature_max_abs_error']<=1e-6 for r in rows)
  result={'passed':passed,'checks':rows,'policy':policy,'seconds':time.monotonic()-start,
      'scope':'Fresh frozen-base pipeline loads exported safetensors and applies the declared timestep gate; compared to direct saved parameter tensors on identical prefixes.'}
  Path(a.output).write_text(json.dumps(result,indent=2));print(json.dumps(result),flush=True)
  if not passed:raise RuntimeError('Exported adapter does not reproduce training checkpoint')
if __name__=='__main__':main()
