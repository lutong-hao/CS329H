"""CPU diagnostic: objective direction and bounded feature-space oracle.
The oracle has arbitrary feature coordinates and is NOT a realizable LoRA model.
"""
import argparse,json
from pathlib import Path
import torch
from spot_controls import loss_and_cotangents,metric_roots
HERE=Path(__file__).resolve().parent;torch.set_num_threads(4)
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--geometry',default=str(HERE/'collected/pilot512/geometry.pt'))
 ap.add_argument('--conditioning',default=str(HERE/'collected/spot512/conditioning.pt'));ap.add_argument('--head',default=str(HERE/'collected/spot512/reward-head.pt'))
 ap.add_argument('--output',default=str(HERE/'feature-headroom.json'));ap.add_argument('--iterations',type=int,default=100)
 ap.add_argument('--mixes',default='0,0.25,1');ap.add_argument('--individual-drift-cap',type=float,default=.05);args=ap.parse_args()
 g=torch.load(args.geometry,map_location='cpu',weights_only=False)
 b=torch.load(args.conditioning,map_location='cpu',weights_only=False);head=torch.load(args.head,map_location='cpu',weights_only=True)
 ids=g['prompt_ids'];u=g['U'];refs=[g['original_features'][pid][:16] for pid in ids];targets=[g['teacher_features'][pid] for pid in ids]
 texts=[b['texts'][next(i for i,r in enumerate(b['prompts']) if r['prompt_id']==pid)].double() for pid in ids]
 def score(f,t):return head['logit_scale'].double().exp()*(torch.nn.functional.normalize(f@head['visual_projection'].double().T,dim=-1)*t).sum(-1)
 result={}
 for mix in [float(s) for s in args.mixes.split(',')]:
  _,roots,_=metric_roots(g['Hc'],mix);metrics,cot=loss_and_cotangents(refs,refs,targets,u,roots)
  rows=[]
  for pid,f,t,grad in zip(ids,refs,texts,cot):
   leaf=f.clone().requires_grad_(True);reward_grad=torch.autograd.grad(score(leaf,t).sum(),leaf)[0]
   cosine=torch.nn.functional.cosine_similarity(-grad,reward_grad,dim=-1)
   rows.append({'prompt_id':pid,'mean_descent_reward_cosine':float(cosine.mean()),'fraction_images_locally_reward_increasing':float((cosine>0).double().mean()),
      'initial_score':float(score(f,t).mean()),'teacher_score':float(score(g['teacher_features'][pid],t).mean())})
  zs=[torch.zeros(len(f),u.shape[1],dtype=torch.double) for f in refs];history=[]
  # Steepest feature descent, with line search and the same1% prompt drift cap.
  current=[f.clone() for f in refs]
  for step in range(args.iterations):
   before,grads=loss_and_cotangents(current,refs,targets,u,roots);chosen=None
   for base_rate in [300.,100.,30.,10.,3.,1.]:
    rate=base_rate*len(ids)/4  # Remove the artificial1/N step-size shrink from equal-prompt averaging.
    candidate=[]
    for pid,f0,z,grad in zip(ids,refs,zs,grads):
     zz=z-rate*(grad@u);cap=.01*g['variances'][pid]
     individual=args.individual_drift_cap*g['variances'][pid]
     zz=zz*(individual/zz.square().sum(-1).clamp_min(1e-30)).sqrt().clamp_max(1)[:,None]
     zz=zz*min(1.,(len(zz)*cap/float(zz.square().sum().clamp_min(1e-30)))**.5)
     assert float(zz.square().sum(-1).mean())<=cap*(1+1e-8)
     assert float(zz.square().sum(-1).max())<=individual*(1+1e-8)
     candidate.append(f0+zz@u.T)
    after,_=loss_and_cotangents(candidate,refs,targets,u,roots)
    if after['total']<before['total']-1e-10:chosen=candidate;break
   if chosen is None:break
   current=chosen;zs=[(f-r)@u for f,r in zip(current,refs)]
   history.append({'step':step,'objective':after['total'],'score_gain':sum(float((score(f,t)-score(r,t)).mean()) for f,r,t in zip(current,refs,texts))/len(ids),
        'drift_squared':after['feature_drift_squared']})
   if (step+1)%10==0:print(json.dumps({'mix':mix,'prompts':len(ids),'completed_iterations':step+1,**history[-1]}),flush=True)
  result[str(mix)]={'initial':metrics,'direction_checks':rows,'oracle_history':history,
      'per_prompt_final_gain':[{'prompt_id':pid,'mean_score_gain':float((score(f,t)-score(r,t)).mean())} for pid,f,r,t in zip(ids,current,refs,texts)],
      'bounds':{'mean_drift_fraction':.01,'individual_drift_fraction':args.individual_drift_cap},
      'interpretation':'Feature-space headroom only. Arbitrary feature movements need not be reachable by the image generator or LoRA.'}
  Path(args.output).write_text(json.dumps(result,indent=2))
  print(json.dumps({'mix':mix,'prompts':len(ids),'initial_objective':metrics['total'],'last_oracle':history[-1] if history else None}),flush=True)
if __name__=='__main__':main()
