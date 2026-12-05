"""Finite-distance stress and preservation ablation on actual smoke features.
These are unconstrained feature-space counterfactuals, not generated images.
"""
from pathlib import Path
import json,math
import torch
from geomloss import SamplesLoss
OUT=Path(__file__).resolve().parent;ROOT=OUT.parents[1]
torch.set_num_threads(2);torch.set_default_dtype(torch.float64)
a=torch.load(ROOT/'output/distillation/gce-check/evidence/output/distillation/gce_smoke/geometry.pt',weights_only=True,map_location='cpu')
h=torch.load(OUT/'smoke-reconstructed-head.pt',weights_only=True,map_location='cpu');u=a['U'].double();w=h['W'];v=h['scaled_text']
sinkhorn=SamplesLoss('sinkhorn',p=2,blur=math.sqrt(.05),scaling=.8,debias=True,backend='tensorized')
records=[];stress=[]
for p in range(2):
 x0=a['original_anchor_features'][p].double();y=a['teacher_features'][p].double();ev,evec=torch.linalg.eigh(a['Hc'][p].double());roots=a['root'][p].double();local_u=u@evec[:,-1:]
 def score(x):return(torch.nn.functional.normalize(x@w.T,dim=-1)*v[p]).sum(-1)
 def transport(x):return sinkhorn((x@u@roots*math.sqrt(.5)).contiguous(),(y@u@roots*math.sqrt(.5)).contiguous())
 def reg(x,kind):
  delta=x-x0
  if kind=='global_preservation':basis=u
  elif kind=='local_rank1_preservation':basis=local_u
  elif kind=='full_feature_proximal':return delta.square().sum(-1).mean()
  else:raise ValueError(kind)
  return (delta-(delta@basis)@basis.T).square().sum(-1).mean()
 def obj(x,kind):return transport(x)+.01*reg(x,kind)
 weak=u@evec[:,0];weak/=weak.norm()
 for norm in [1,5,20,50]:
  for sign in [-1,1]:
   delta=sign*norm*weak;new=x0+delta
   stress.append({'prompt_id':p,'per_image_displacement_norm':norm,'sign':sign,'self_movement_ground_cost':float((delta@u)@a['Hc'][p].double()@(delta@u)/4),'global_preservation_cost':float(reg(new,'global_preservation')),'local_rank1_preservation_cost':float(reg(new,'local_rank1_preservation')),'score_changes':(score(new)-score(x0)).tolist()})
 for kind in ['global_preservation','local_rank1_preservation','full_feature_proximal']:
  x=x0.clone();trace=[];path=0
  for step in range(81):
   trace.append({'step':step,'score_mean':float(score(x).mean()),'score_changes':(score(x)-score(x0)).tolist(),'transport':float(transport(x)),'preservation':float(reg(x,kind)),'total_objective':float(obj(x,kind)),'displacement_norm':float((x-x0).norm()),'weak_local_displacement_norm':float(((x-x0)-((x-x0)@local_u)@local_u.T).norm()),'path_length':path})
   if step==80:break
   q=x.detach().requires_grad_();objective=obj(q,kind);g=torch.autograd.grad(objective,q)[0];direction=-g/(g.norm()+1e-30);rate=.25
   for attempt in range(14):
    candidate=x+rate*direction
    if obj(candidate,kind)<objective.detach():break
    rate*=.5
   else:rate=0;candidate=x
   x=candidate.detach();path+=rate
  records.append({'prompt_id':p,'arm':kind,'preservation_weight':.01,'trace':trace})
output={'scope':'Actual two-prompt rank4 smoke features; unconstrained feature-space counterfactual. Different preservation changes the objective. Hyperparameters not held-out selected or validated on generated images.','stress':stress,'arms':records}
(OUT/'smoke-weak-direction-control.json').write_text(json.dumps(output,indent=2))
for r in records:
 print(r['prompt_id'],r['arm'],r['trace'][0]['score_mean'],r['trace'][-1])
