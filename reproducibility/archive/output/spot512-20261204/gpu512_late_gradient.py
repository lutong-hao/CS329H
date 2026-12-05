"""Actual-objective directional finite differences at a trained gated checkpoint.
Probe uses four training prompts and four fixed source images each. No update is
retained, and the input checkpoint is never overwritten.
"""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import argparse,json,time,traceback
from pathlib import Path
import torch
from distillation.config import Config
from distillation.models import StudentSampler,PickScoreFeatures
from distillation.numerics import strict_numerics
from gpu_ot_comparison import flat
from spot_controls import loss_and_cotangents

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--checkpoint',required=True);ap.add_argument('--geometry',required=True);ap.add_argument('--output',required=True)
 ap.add_argument('--cache',default='/opt/cs329h/results/spot512');ap.add_argument('--max-seconds',type=float,default=240);a=ap.parse_args()
 start=time.monotonic();cache=Path(a.cache);load=lambda p:torch.load(p,map_location='cpu',weights_only=False)
 bank=load(cache/'conditioning.pt');geometry=load(a.geometry);checkpoint=load(a.checkpoint);assert checkpoint['variant']=='gated_local'
 ids=geometry['prompt_ids'][:4];cfg=Config(**checkpoint['config']);cfg.gradient_steps=2
 refs=[geometry['original_features'][pid][:4].double() for pid in ids];targets=[geometry['teacher_features'][pid].double() for pid in ids]
 records={pid:[load(cache/'cache'/str(pid)/f'{j:03d}.pt') for j in range(4)] for pid in ids}
 def check():
  if time.monotonic()-start>a.max_seconds:raise TimeoutError('Late gradient probe time bound')
 def objective(features):return loss_and_cotangents(features,refs,targets,geometry['U'].double(),geometry['local_root'][:4].double())
 output=Path(a.output);output.parent.mkdir(parents=True,exist_ok=True)
 torch.manual_seed(329);torch.set_num_threads(4)
 with strict_numerics(True):
  torch.use_deterministic_algorithms(True,warn_only=False)
  student=StudentSampler(cfg,trainable=True);reward=PickScoreFeatures(cfg);params=student.parameters()
  assert [n for n,p in student.pipe.unet.named_parameters() if p.requires_grad]==bank['parameter_names']
  assert len(params)==len(checkpoint['parameters'])
  with torch.no_grad():
   for p,p0 in zip(params,checkpoint['parameters']):assert p.shape==p0.shape;p.copy_(p0)
  student.pipe.text_encoder.to('cpu');torch.cuda.empty_cache();original=[p.detach().clone() for p in params]
  def collect():
   features=[]
   for p in params:p.requires_grad_(False)
   try:
    with torch.no_grad():
     for pid in ids:
      fs=[]
      for r in records[pid]:
       check();im=student.sample(student.noise(r['seed']),bank['conditions'][pid].cuda(),2,checkpointing=False,prefix=r['prefix'].cuda())
       fs.append(reward.encode_images(im,checkpointing=False).detach().cpu().double());del im
      features.append(torch.cat(fs))
   finally:
    for p in params:p.requires_grad_(True)
   return features
  try:
   features=collect();before,cotangents=objective(features);gradient=torch.zeros(sum(p.numel() for p in params));max_replay=0.
   for i,pid in enumerate(ids):
    for j,r in enumerate(records[pid]):
     check();im=student.sample(student.noise(r['seed']),bank['conditions'][pid].cuda(),2,checkpointing=True,prefix=r['prefix'].cuda())
     f=reward.encode_images(im,checkpointing=True);error=float((f.detach().cpu().double()-features[i][j:j+1]).abs().max());max_replay=max(max_replay,error)
     assert error<=1e-6
     gradient+=flat(torch.autograd.grad(f,params,grad_outputs=cotangents[i][j:j+1].float().cuda(),allow_unused=True),params);del im,f
   assert torch.isfinite(gradient).all() and gradient.norm()>0
   direction=gradient/gradient.double().norm();pieces=[x.reshape(p.shape).to(p) for x,p in zip(direction.split([p.numel() for p in params]),params)];checks=[]
   for radius in [1e-3,3e-4]:
    values=[];actual=[]
    for sign in [-1,1]:
     with torch.no_grad():
      for p,p0,d in zip(params,original,pieces):p.copy_(p0+sign*radius*d)
      actual.append(flat([p-p0 for p,p0 in zip(params,original)],params))
     values.append(objective(collect())[0]['total'])
    predicted=float(gradient.double()@(actual[1]-actual[0]).double());observed=values[1]-values[0]
    checks.append({'radius':radius,'predicted_difference':predicted,'observed_difference':observed,'relative_error':abs(predicted-observed)/abs(predicted)})
   result={'checkpoint':a.checkpoint,'checkpoint_update':checkpoint['step']+1,'prompt_ids':ids,'source_images_per_prompt':4,'before':before,
       'gradient_norm':float(gradient.double().norm()),'max_replay_error':max_replay,'checks':checks,
       'passed':min(r['relative_error'] for r in checks)<=.05,'seconds':time.monotonic()-start,
       'scope':'Directional derivative at trained weights, on a4-prompt×4-source probe with full teacher banks and frozen main geometry. Not a universal derivative bound.'}
   output.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result),flush=True)
  finally:
   with torch.no_grad():
    for p,p0 in zip(params,original):p.copy_(p0)
if __name__=='__main__':main()
