"""Training-only sample sufficiency checks, with no new model generation.
The full empirical bank is a reference, not ground-truth population geometry.
"""
import argparse,json,math
from pathlib import Path
import torch
torch.set_num_threads(4)
def head_gradients(f,t,head):
 w=head['visual_projection'].double();v=f.double()@w.T;n=v.norm(dim=-1,keepdim=True)
 q=t.double()[None,:]-(v*t.double()).sum(-1,keepdim=True)*v/n.square()
 return head['logit_scale'].double().exp()*(q/n)@w
def weighted_h(gt,gs):return .5*(gt.T@gt/len(gt)+gs.T@gs/len(gs))
def describe(values):
 x=torch.tensor(values,dtype=torch.double)
 return {'mean':float(x.mean()),'median':float(x.median()),'p95':float(torch.quantile(x,.95)),'max':float(x.max())}
def analyze(g,b,head):
 ids=g['prompt_ids'];index={r['prompt_id']:i for i,r in enumerate(b['prompts'])}
 assert all(b['prompts'][index[pid]]['split']=='train' for pid in ids)
 local=[];u=g['U'].double();dimension=u.shape[0]
 counts=sorted(set([n for n in [16,32,64,128] if n<=len(ids)]+[len(ids)]))
 accumulated=torch.zeros(dimension,dimension,dtype=torch.double);accumulated_full=torch.zeros_like(accumulated);prefix_fits={}
 mean_gradient=torch.zeros(dimension,dtype=torch.double);prompt_geometry=[]
 for number,pid in enumerate(ids,1):
  t=b['texts'][index[pid]];gt=head_gradients(g['teacher_features'][pid],t,head);gs=head_gradients(g['original_features'][pid],t,head)
  accumulated+=weighted_h(gt,gs[:16]);accumulated_full+=weighted_h(gt,gs)
  mu=.5*(gt.mean(0)+gs.mean(0));mean_gradient+=mu/len(ids)
  saved_hc=g['Hc'][number-1].double();local_values=torch.linalg.eigvalsh(saved_hc).clamp_min(0)
  prompt_geometry.append({'prompt_id':pid,'teacher_anchors':len(gt),'student_anchors':len(gs),
      'mean_gradient_trace_fraction':float((mu@u).square().sum()/torch.trace(saved_hc)),
      'top_eigenvalue_trace_fraction':float(local_values[-1]/local_values.sum()),
      'participation_ratio':float(local_values.sum().square()/local_values.square().sum())})
  if number in counts:prefix_fits[number]=accumulated.clone()/number
  if len(gs)>=32:
   zt,zs=gt@u,gs@u;h=weighted_h(zt,zs);a=weighted_h(zt,zs[:16]);eig,v=torch.linalg.eigh(h);ae,av=torch.linalg.eigh(a)
   local.append({'prompt_id':pid,'student_anchors':[16,len(gs)],'teacher_anchors':len(gt),
       'relative_frobenius_difference':float((a-h).norm()/h.norm()),'relative_trace_difference':float(torch.trace(a)/torch.trace(h)-1),
       'dominant_direction_angle_degrees':math.degrees(math.acos(min(1.,abs(float(v[:,-1]@av[:,-1]))))),
       'top_trace_fraction_16':float(ae[-1]/ae.sum()),'top_trace_fraction_full':float(eig[-1]/eig.sum())})
 reference=accumulated/len(ids);refev,refu=torch.linalg.eigh(reference);refu=refu[:,-u.shape[1]:]
 full_reference=accumulated_full/len(ids);reconstruction_error=float((full_reference-g['H']).norm()/g['H'].norm())
 if reconstruction_error>1e-4:raise RuntimeError(f'Reward-head reconstruction differs from GPU H: {reconstruction_error}')
 curves=[]
 for count in counts:
  fit=prefix_fits[count];ev,q=torch.linalg.eigh(fit);q=q[:,-u.shape[1]:]
  captured=float(torch.trace(q.T@reference@q)/torch.trace(reference));sv=torch.linalg.svdvals(refu.T@q).clamp(0,1)
  oob=(accumulated-count*fit)/(len(ids)-count) if count<len(ids) else None
  curves.append({'training_prompts':count,'rank':u.shape[1],
      'reference_gradient_energy_captured':captured,'fit_energy_captured':float(ev[-u.shape[1]:].sum()/ev.sum()),
      'other_training_prompts_energy_captured':float(torch.trace(q.T@oob@q)/torch.trace(oob)) if oob is not None else None,
      'relative_H_difference':float((fit-reference).norm()/reference.norm()),
      'median_principal_angle_degrees':float(torch.rad2deg(torch.acos(sv)).median())})
 result={'training_prompts':len(ids),'head_reconstruction_relative_error':reconstruction_error,
     'local_anchor_count_checks':local,'global_prompt_count_checks':curves,
     'per_prompt_geometry':prompt_geometry,
     'local_metric_summary':{key:describe([r[key] for r in prompt_geometry]) for key in ['mean_gradient_trace_fraction','top_eigenvalue_trace_fraction','participation_ratio']},
     'limitations':['Full empirical bank is a reference, not population ground truth.','No held-out test prompt used. OOB here means other prompts within the training pool.',
                    'More prompts and more within-prompt anchors address different estimation errors.']}
 full_values=torch.linalg.eigvalsh(full_reference).flip(0).clamp_min(0)
 result['full_global_geometry']={'mean_gradient_trace_fraction':float(mean_gradient.square().sum()/torch.trace(full_reference)),
     'top_eigenvalue_trace_fraction':float(full_values[0]/full_values.sum()),
     'participation_ratio':float(full_values.sum().square()/full_values.square().sum()),
     'energy_by_rank':{str(rank):float(full_values[:rank].sum()/full_values.sum()) for rank in [1,8,16,32,64,128,256,512] if rank<=dimension}}
 if local:
  result['local_summary']={k:describe([r[k] for r in local]) for k in ['relative_frobenius_difference','dominant_direction_angle_degrees']}
 return result
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--geometry',required=True);ap.add_argument('--conditioning',required=True);ap.add_argument('--head',required=True);ap.add_argument('--output',required=True);a=ap.parse_args()
 result=analyze(torch.load(a.geometry,map_location='cpu',weights_only=False),torch.load(a.conditioning,map_location='cpu',weights_only=False),torch.load(a.head,map_location='cpu',weights_only=True))
 Path(a.output).write_text(json.dumps(result,indent=2));print(json.dumps({k:v for k,v in result.items() if k!='local_anchor_count_checks'},indent=2))
if __name__=='__main__':main()
