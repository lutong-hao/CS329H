"""Audit matched target arms from saved features; report only the purposive cohort."""
import json
from pathlib import Path
import torch
from weighted_target_controls import weighted_sinkhorn
HERE=Path(__file__).resolve().parent;torch.set_num_threads(4)
def main():
 root=HERE/'collected/target-probe512';load=lambda p:torch.load(p,map_location='cpu',weights_only=False)
 complete=json.loads((root/'complete.json').read_text());protocol=json.loads((root/'protocol.json').read_text())
 shared=json.loads((root/'shared-graph-validation.json').read_text());assert shared['passed']
 geometry=load(HERE/'collected/main512/geometry.pt');bank=load(HERE/'collected/spot512/conditioning.pt');head=load(HERE/'collected/spot512/reward-head.pt')
 u=geometry['U'].double();ids=protocol['prompt_ids'];assert ids==[372,0,328,63]
 index={r['prompt_id']:i for i,r in enumerate(bank['prompts'])}
 def score(f,pid):
  return head['logit_scale'].double().exp()*(torch.nn.functional.normalize(f.double()@head['visual_projection'].double().T,dim=-1)*bank['texts'][index[pid]].double()).sum(-1)
 def metrics(features,variant):
  transports=[];preservations=[];drifts=[]
  for pid in ids:
   f=features[pid].double();choice=protocol['target_choices'][str(pid)];original=geometry['original_features'][pid][:16].double()
   if variant=='uniform_teacher':target=geometry['teacher_features'][pid].double();b=torch.full((len(target),),1/len(target),dtype=torch.double)
   else:
    target=geometry['teacher_features'][pid].double() if choice['target_family']=='SDXL' else original
    b=torch.tensor(choice['selected_weights'],dtype=torch.double);assert (b>0).all() and float(1/b.square().sum())>=len(b)/2-1e-8
   root_metric=geometry['local_root'][geometry['prompt_ids'].index(pid)].double();a=torch.full((len(f),),1/len(f),dtype=torch.double)
   transports.append(weighted_sinkhorn(f@u@root_metric*(2/u.shape[1])**.5,target@u@root_metric*(2/u.shape[1])**.5,a,b))
   delta=f-original;outside=delta-(delta@u)@u.T;preservations.append(outside.square().sum(-1).mean());drifts.append(delta.square().sum(-1).mean())
  t=float(torch.stack(transports).mean());p=float(torch.stack(preservations).mean())
  return {'transport':t,'preservation':p,'total':t+.01*p,'feature_drift_squared':float(torch.stack(drifts).mean())}
 rows=[];max_error=0.;max_score_error=0.;all_prompt_scores={}
 for variant in protocol['arms']:
  summary=json.loads((root/variant/'summary.json').read_text());state=load(root/variant/'features.pt');checkpoint=load(root/variant/'checkpoint.pt')
  before=metrics(state['before'],variant)
  for k,v in before.items():max_error=max(max_error,abs(v-summary['before'][k]))
  accepted=summary['accepted_scale'] is not None;assert checkpoint['accepted']==int(accepted)
  counters=sorted(set(float(s['step']) for s in checkpoint['optimizer']['state'].values()));assert counters==([1.] if accepted else [])
  if accepted:
   after=metrics(state['after'],variant)
   for k,v in after.items():max_error=max(max_error,abs(v-summary['after'][k]))
   required=max(1e-7,-1e-4*summary['accepted_scale']*summary['linear_prediction_full_scale'])
   assert before['total']-after['total']>=required-1e-10
   means=[];individual=[]
   for pid,f in state['after'].items():
    d=(f-geometry['original_features'][pid][:16]).square().sum(-1)/geometry['variances'][pid]
    means.append(float(d.mean()));individual.append(float(d.max()))
   means.extend(float((f-geometry['original_features'][pid][:len(f)]).square().sum(-1).mean()/geometry['variances'][pid]) for pid,f in state['guards'].items())
   assert max(means)<=.01 and max(individual)<=.05
  else:
   for actual,original in zip(checkpoint['parameters'],bank['initial_parameters']):assert torch.equal(actual.cpu(),original)
  by_scope={}
  for scope,features_path,scores_path in [('training',None,'training-scores.json'),('geometry_only_noise','new-noise-features.pt','new-noise-scores.json')]:
   features=load(root/variant/features_path) if features_path else state['after']
   if features is None:continue
   scores=json.loads((root/variant/scores_path).read_text());prompt_scores=[]
   for pid in ids:
    rs=sorted([r for r in scores if r['prompt_id']==pid],key=lambda r:r['sample']);assert len(rs)==len(features[pid])
    reconstructed=score(features[pid],pid);error=float((reconstructed-torch.tensor([r['score'] for r in rs],dtype=torch.double)).abs().max());max_score_error=max(max_score_error,error)
    for r in rs:
     cached=load(HERE/f'collected/spot512/cache/{pid}/{r["sample"]:03d}.pt');assert cached['seed']==r['seed'] and cached['score']==r['base_score']
    prompt_scores.append({'prompt_id':pid,'mean_score_change':sum(r['score']-r['base_score'] for r in rs)/len(rs)})
   by_scope[scope]={'images':len(scores),'mean_score_change':sum(r['mean_score_change'] for r in prompt_scores)/len(prompt_scores),'per_prompt':prompt_scores}
  rows.append({'variant':variant,'accepted_scale':summary['accepted_scale'],'objective_before':before['total'],
     'objective_after':summary['after']['total'] if accepted else before['total'],'score_results':by_scope,'gradient_norm':summary['gradient_norm']})
  all_prompt_scores[variant]=by_scope
 assert max_error<1e-8 and max_score_error<1e-4
 differences={scope:all_prompt_scores['preferred_available'][scope]['mean_score_change']-all_prompt_scores['uniform_teacher'][scope]['mean_score_change'] for scope in ['training','geometry_only_noise'] if all(scope in all_prompt_scores[v] for v in protocol['arms'])}
 result={'passed':True,'prompts':4,'arms':rows,'preferred_minus_uniform_score_change':differences,'target_choices':protocol['target_choices'],
  'max_recomputed_objective_error':max_error,'max_score_reconstruction_error':max_score_error,'shared_graph_validation':shared,'seconds':complete['seconds'],
  'limitations':['Four predeclared failure-case prompts, one update per arm, same original initialization. No population efficacy or long-training conclusion.',
    'Preferred targets can change both weighting and model family. This is not an isolated weighting-only ablation.',
    'The additional noise samples were excluded from gradient updates but their original features were used in geometry.',
    'Each arm has its own objective; raw objective values across arms are not comparable. PickScore is not independent human preference validation.']}
 if (root/'initial-gradients.pt').exists():
  gradients=load(root/'initial-gradients.pt')['gradients']
  result['matched_initial_parameter_gradient_cosine']=float(torch.nn.functional.cosine_similarity(gradients['uniform_teacher'].double(),gradients['preferred_available'].double(),dim=0))
 (HERE/'target-probe-analysis.json').write_text(json.dumps(result,indent=2)+'\n')
 print(json.dumps({k:v for k,v in result.items() if k!='target_choices'},indent=2))
if __name__=='__main__':main()
