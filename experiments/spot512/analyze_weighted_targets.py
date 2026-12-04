"""Probe target distribution changes on all128 training banks, without GPU work.
No modified target is used by the primary GPU training run.
"""
import json
from pathlib import Path
import numpy as np
import torch
from .weighted_target_controls import preference_weights,weighted_sinkhorn
from .analyze_teacher_quality import winner_tilt
from .analyze_geometry_stability import head_gradients
from .spot_controls import converged_sinkhorn
from .paths import RUN_ROOT as HERE;torch.set_num_threads(4)
def main():
 load=lambda p:torch.load(p,map_location='cpu',weights_only=False)
 geometry=load(HERE/'collected/main512/geometry.pt');bank=load(HERE/'collected/spot512/conditioning.pt');head=load(HERE/'collected/spot512/reward-head.pt')
 quality={r['prompt_id']:r for r in json.loads((HERE/'main-teacher-quality.json').read_text())['per_prompt']}
 index={r['prompt_id']:i for i,r in enumerate(bank['prompts'])};u=geometry['U'].double();k=u.shape[1]
 result={};maximum_uniform_error=0.
 for policy in ['uniform_teacher','human_winner_tilt','pickscore_teacher_tilt','pickscore_original_student_tilt']:
  rows=[]
  for i,pid in enumerate(geometry['prompt_ids']):
   original=geometry['original_features'][pid][:16].double();teacher=geometry['teacher_features'][pid].double();text=bank['texts'][index[pid]].double()
   def score(f):return head['logit_scale'].double().exp()*(torch.nn.functional.normalize(f@head['visual_projection'].double().T,dim=-1)*text).sum(-1)
   original_scores=score(original);teacher_scores=score(teacher);target=teacher
   if policy=='uniform_teacher':weights=torch.full((len(teacher),),1/len(teacher),dtype=torch.double);strength=0.
   elif policy=='human_winner_tilt':weights,strength=winner_tilt(torch.tensor(quality[pid]['source_ever_won']))
   elif policy=='pickscore_teacher_tilt':weights,strength=preference_weights(teacher_scores)
   else:target=original;weights,strength=preference_weights(original_scores)
   source=torch.full((len(original),),1/len(original),dtype=torch.double);leaf=original.clone().requires_grad_()
   root=geometry['local_root'][i].double();z=(leaf@u)@root*(2/k)**.5;y=(target@u)@root*(2/k)**.5
   value=weighted_sinkhorn(z,y,source,weights);gradient=torch.autograd.grad(value,leaf)[0]
   if policy=='uniform_teacher':
    reference=converged_sinkhorn(z.detach(),y);maximum_uniform_error=max(maximum_uniform_error,abs(float(value)-float(reference)))
    assert abs(float(value)-float(reference))<1e-9
   reward_gradient=head_gradients(original,text,head);cosines=torch.nn.functional.cosine_similarity(-gradient,reward_gradient,dim=-1)
   rows.append({'prompt_id':pid,'target_images':len(target),'target_effective_sample_size':float(1/weights.square().sum()),'tilt_strength':strength,
       'target_mean_score_minus_student_mean':float(weights@score(target)-original_scores.mean()),'initial_transport':float(value),
       'mean_descent_reward_cosine':float(cosines.mean()),'fraction_source_images_with_reward_increasing_direction':float((cosines>0).double().mean()),
       'mean_score_directional_derivative':float((-gradient*reward_gradient).sum(-1).mean())})
  result[policy]={'training_prompts':len(rows),'mean_target_score_gap':float(np.mean([r['target_mean_score_minus_student_mean'] for r in rows])),
      'negative_target_mean_gap_prompts':sum(r['target_mean_score_minus_student_mean']<0 for r in rows),
      'mean_descent_reward_cosine':float(np.mean([r['mean_descent_reward_cosine'] for r in rows])),
      'negative_mean_reward_direction_prompts':sum(r['mean_score_directional_derivative']<0 for r in rows),
      'mean_fraction_reward_increasing_source_directions':float(np.mean([r['fraction_source_images_with_reward_increasing_direction'] for r in rows])),
      'mean_initial_transport':float(np.mean([r['initial_transport'] for r in rows])),
      'per_prompt':rows}
  print(json.dumps({'policy':policy,**{k:v for k,v in result[policy].items() if k!='per_prompt'}}),flush=True)
 output={'policies':result,'maximum_uniform_solver_disagreement':maximum_uniform_error,
     'limitations':['CPU initial-feature derivative probes only; no weighted-target LoRA has been trained by this script.',
      'All variants keep the main training H/U/Hc fixed. Weights are fixed from original banks, not differentiated through.',
      'PickScore is both a target-weighting model and diagnostic score here; this is not independent human validation.',
      'The original-student target variant changes the target family from SDXL distillation to preference-weighted self-distillation.',
      'All weights remain positive and effective sample size is at least half the corresponding target bank; this does not guarantee preserved semantic diversity.']}
 (HERE/'weighted-target-analysis.json').write_text(json.dumps(output,indent=2)+'\n')
if __name__=='__main__':main()
