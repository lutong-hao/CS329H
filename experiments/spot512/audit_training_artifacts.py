"""Recompute logged objectives and drift bounds from saved per-update features.
Also verify Adam counters and score reconstruction using collected artifacts.
"""
import argparse,json,math
from pathlib import Path
import torch
from .spot_controls import loss_and_cotangents
from .analyze_geometry_stability import head_gradients
from .paths import RUN_ROOT as HERE;torch.set_num_threads(4)
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--directory',default=str(HERE/'collected/main512'))
 ap.add_argument('--variant',default='gated_local');ap.add_argument('--output',default=str(HERE/'training-artifact-audit.json'));a=ap.parse_args()
 directory=Path(a.directory);variant=directory/a.variant;load=lambda p:torch.load(p,map_location='cpu',weights_only=False)
 assert a.variant=='gated_local','This auditor is for the declared primary local-metric objective'
 geometry=load(directory/'geometry.pt');bank=load(HERE/'collected/spot512/conditioning.pt');head=load(HERE/'collected/spot512/reward-head.pt')
 history=json.loads((variant/'history.json').read_text());checkpoint=load(variant/'checkpoint.pt')
 assert checkpoint['variant']==a.variant
 assert checkpoint['step']+1==len(history)
 accepted=sum(r['accepted_scale'] is not None for r in history);assert checkpoint['accepted']==accepted
 counters=sorted(set(float(s['step']) for s in checkpoint['optimizer']['state'].values()));assert counters==[float(accepted)] if accepted else not counters
 for p in checkpoint['parameters']:assert torch.isfinite(p).all()
 for s in checkpoint['optimizer']['state'].values():
  for key in ['exp_avg','exp_avg_sq']:assert torch.isfinite(s[key]).all()
  assert (s['exp_avg_sq']>=0).all()
 u=geometry['U'].double();ids=geometry['prompt_ids'];roots=geometry['local_root'].double();gradient_checks=[]
 index={r['prompt_id']:i for i,r in enumerate(bank['prompts'])};checks=[];prompt_outcomes=[];maximum_score_error=0.;maximum_metric_error=0.
 def score(f,pid):
  projected=f@head['visual_projection'].double().T;text=bank['texts'][index[pid]].double()
  return head['logit_scale'].double().exp()*(torch.nn.functional.normalize(projected,dim=-1)*text).sum(-1)
 for row in history:
  state=load(variant/'features'/f'step-{row["step"]+1:04d}.pt');pids=row['prompt_ids']
  assert state['prompt_ids']==pids and state['step']==row['step'] and state['accepted_scale']==row['accepted_scale']
  if 'gradient_agreement' in row:
   agreement=row['gradient_agreement'];norms=torch.tensor(agreement['prompt_gradient_norms'],dtype=torch.double)
   cosine=torch.tensor(agreement['prompt_gradient_cosines'],dtype=torch.double)
   recovered=float((cosine*norms[:,None]*norms[None,:]).sum().clamp_min(0).sqrt())
   assert math.isclose(recovered,row['gradient_norm'],rel_tol=1e-4,abs_tol=1e-8)
  for r in row['gradient_images']:assert r['replay_error']<=1e-6 and math.isfinite(r['norm'])
  before,cotangents=loss_and_cotangents(state['before'],[geometry['original_features'][p][:len(f)] for p,f in zip(pids,state['before'])],
      [geometry['teacher_features'][p] for p in pids],u,roots[[ids.index(p) for p in pids]])
  feature_norms=torch.cat([c.norm(dim=-1) for c in cotangents]);parameter_norms=torch.tensor([r['norm'] for r in row['gradient_images']],dtype=torch.double)
  assert len(feature_norms)==len(parameter_norms)
  fg=torch.stack([c.sum(0) for c in cotangents]);fn=fg.norm(dim=-1);fc=(fg@fg.T)/(fn[:,None]*fn[None,:]).clamp_min(1e-30)
  offdiag=~torch.eye(len(pids),dtype=torch.bool)
  halves=[sum(c[:len(c)//2].sum(0) for c in cotangents),sum(c[len(c)//2:].sum(0) for c in cotangents)]
  gains=parameter_norms/feature_norms.clamp_min(1e-30);parameter_cosines=torch.tensor(row['gradient_agreement']['prompt_gradient_cosines'],dtype=torch.double)
  gradient_checks.append({'step':row['step'],'images':len(feature_norms),'feature_top5_energy_fraction':float(feature_norms.square().topk(min(5,len(feature_norms))).values.sum()/feature_norms.square().sum()),
      'parameter_top5_energy_fraction':float(parameter_norms.square().topk(min(5,len(parameter_norms))).values.sum()/parameter_norms.square().sum()),
      'directional_vjp_gain_median':float(gains.median()),'directional_vjp_gain_max':float(gains.max()),
      'feature_cross_prompt_cosine_mean':float(fc[offdiag].mean()),'parameter_cross_prompt_cosine_mean':float(parameter_cosines[offdiag].mean()),
      'feature_image_halves_cosine':float(torch.nn.functional.cosine_similarity(halves[0],halves[1],dim=0)),
      'parameter_image_halves_cosine':row['gradient_agreement']['within_prompt_sample_halves_cosine']})
  for key in ['total','transport','preservation','feature_drift_squared']:
   error=abs(before[key]-row['before'][key]);maximum_metric_error=max(maximum_metric_error,error);assert error<1e-8
  if state['after'] is None:
   assert row['accepted_scale'] is None;checks.append({'step':row['step'],'accepted':False});continue
  after,_=loss_and_cotangents(state['after'],[geometry['original_features'][p][:len(f)] for p,f in zip(pids,state['after'])],
      [geometry['teacher_features'][p] for p in pids],u,roots[[ids.index(p) for p in pids]])
  for key in ['total','transport','preservation','feature_drift_squared']:
   error=abs(after[key]-row['after'][key]);maximum_metric_error=max(maximum_metric_error,error);assert error<1e-8
  required=max(1e-7,-1e-4*row['accepted_scale']*row['linear_prediction_full_scale'])
  assert before['total']-after['total']>=required-1e-10
  ratios=[];individual=[]
  for pi,(pid,f) in enumerate(zip(pids,state['after'])):
   d=(f-geometry['original_features'][pid][:len(f)]).square().sum(-1)/geometry['variances'][pid]
   ratios.append(float(d.mean()));individual.append(float(d.max()))
   recorded=[r['score'] for r in state['scores_after'] if r['prompt_id']==pid]
   assert len(recorded)==len(f);error=float((score(f,pid)-torch.tensor(recorded,dtype=torch.double)).abs().max())
   maximum_score_error=max(maximum_score_error,error);assert error<1e-4
   base_score=float(score(geometry['original_features'][pid][:len(f)],pid).mean());before_score=float(score(state['before'][pi],pid).mean())
   after_score=float(score(f,pid).mean());teacher_score=float(score(geometry['teacher_features'][pid],pid).mean())
   movement=f-state['before'][pi];reward_gradient=head_gradients(state['before'][pi],bank['texts'][index[pid]],head)
   prompt_outcomes.append({'step':row['step'],'prompt_id':pid,'teacher_score_gap':teacher_score-base_score,
      'score_change_this_update':after_score-before_score,'score_change_from_original':after_score-base_score,
      'mean_reward_movement_cosine':float(torch.nn.functional.cosine_similarity(reward_gradient,movement,dim=-1).mean()),
      'mean_objective_descent_movement_cosine':float(torch.nn.functional.cosine_similarity(-cotangents[pi],movement,dim=-1).mean()),
      'linearized_reward_gain_this_update':float((reward_gradient*movement).sum(-1).mean()),
      'unconstrained_linear_reward_bound_at_same_image_drifts':float((reward_gradient.norm(dim=-1)*movement.norm(dim=-1)).mean()),
      'transport_decrease_this_update':before['per_prompt'][pi]['transport']-after['per_prompt'][pi]['transport'],
      'preservation_change_this_update':after['per_prompt'][pi]['preservation']-before['per_prompt'][pi]['preservation']})
  guards=[]
  for pid,f in zip(state['guards']['prompt_ids'],state['guards']['features']):
   guards.append(float((f-geometry['original_features'][pid][:len(f)]).square().sum(-1).mean()/geometry['variances'][pid]))
  assert max(ratios+guards)<=.01+1e-12 and max(individual)<=.05+1e-12
  trial=next(r for r in row['trials'] if r['scale']==row['accepted_scale'])
  for measured,key in [(max(ratios),'max_normalized_drift'),(max(guards,default=0.),'max_guard_normalized_drift'),(max(individual),'max_individual_normalized_drift')]:
   assert abs(measured-trial[key])<1e-10
  checks.append({'step':row['step'],'accepted':True,'objective_decrease':before['total']-after['total'],
      'max_batch_mean_drift_ratio':max(ratios),'max_guard_mean_drift_ratio':max(guards,default=0.),'max_batch_individual_drift_ratio':max(individual)})
 groups={}
 for title,positive in [('teacher_mean_above_original',True),('teacher_mean_at_or_below_original',False)]:
  rs=[r for r in prompt_outcomes if (r['teacher_score_gap']>0)==positive]
  if rs:groups[title]={'prompt_updates':len(rs),'mean_score_change_this_update':sum(r['score_change_this_update'] for r in rs)/len(rs),
     'mean_score_change_from_original':sum(r['score_change_from_original'] for r in rs)/len(rs),
     'fraction_score_increasing_updates':sum(r['score_change_this_update']>0 for r in rs)/len(rs)}
 rejected_trials=[(r,t) for r in history for t in r['trials'] if not t['passed']]
 rejection_summary={'candidate_trials':sum(len(r['trials']) for r in history),'rejected_trials':len(rejected_trials),
     'insufficient_objective_decrease':sum(r['before']['total']-t['objective']['total']<t['required_decrease'] for r,t in rejected_trials),
     'failed_batch_mean_drift':sum(t['max_normalized_drift']>.01 for r,t in rejected_trials),
     'failed_guard_mean_drift':sum(t['max_guard_normalized_drift']>.01 for r,t in rejected_trials),
     'failed_batch_individual_drift':sum(t['max_individual_normalized_drift']>.05 for r,t in rejected_trials)}
 result={'passed':True,'updates':len(history),'accepted':accepted,'adam_counters':counters,'max_recomputed_metric_error':maximum_metric_error,
     'max_double_head_vs_gpu_score_error':maximum_score_error,'checks':checks,
     'gradient_diagnostics':gradient_checks,'prompt_outcomes':prompt_outcomes,'target_gap_groups':groups,'line_search_rejections':rejection_summary,
     'gradient_diagnostic_means':{key:sum(r[key] for r in gradient_checks)/len(gradient_checks) for key in gradient_checks[0] if key not in ['step','images']},
     'gradient_scope':'Feature cosines sum cotangents in common feature coordinates, corresponding to hypothetical shared feature translations; parameter cosines use actual LoRA gradients. VJP ratios concern the observed directions, not operator norms. Image halves share empirical OT couplings.',
     'reward_bound_scope':'The per-image Cauchy-Schwarz bound fixes each observed feature-movement length and permits arbitrary directions. It is a local linear feature-space bound, not a realizable LoRA improvement or a nonlinear reward bound.',
     'scope':'CPU recomputation from saved before/after/guard feature tensors verifies logged objective decreases, drift constraints, score reconstruction and optimizer counters. It does not independently regenerate every image or establish global objective monotonicity.'}
 Path(a.output).write_text(json.dumps(result,indent=2)+'\n');print(json.dumps({k:v for k,v in result.items() if k not in ['checks','gradient_diagnostics','prompt_outcomes']},indent=2))
if __name__=='__main__':main()
