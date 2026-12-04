"""Decompose final paired image-feature drift and check reward linearization."""
import argparse,json
from pathlib import Path
import torch
from .analyze_geometry_stability import head_gradients
torch.set_num_threads(4)
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--geometry',required=True);ap.add_argument('--conditioning',required=True)
 ap.add_argument('--head',required=True);ap.add_argument('--cache',required=True);ap.add_argument('--features',required=True)
 ap.add_argument('--scores',required=True);ap.add_argument('--output',required=True);a=ap.parse_args()
 load=lambda p:torch.load(p,map_location='cpu',weights_only=False)
 geom,bank,head,trained=map(load,[a.geometry,a.conditioning,a.head,a.features]);rows=json.loads(Path(a.scores).read_text())
 index={r['prompt_id']:i for i,r in enumerate(bank['prompts'])};u=geom['U'].double();results=[];maximum_score_error=0.
 _,global_vectors=torch.linalg.eigh(geom['H'].double());global_vectors=global_vectors.flip(1)
 ranks=[rank for rank in [16,32,64,128,256] if rank<=len(global_vectors)]
 for pid,ft in trained.items():
  rs=sorted((r for r in rows if r['prompt_id']==pid),key=lambda r:r['sample']);assert len(rs)==len(ft)
  original=[load(Path(a.cache)/str(pid)/f"{r['sample']:03d}.pt") for r in rs]
  assert all(x['seed']==y['seed'] for x,y in zip(original,rs))
  f0=torch.cat([r['feature'] for r in original]).double();ft=ft.double();delta=ft-f0
  def score(f):
   projected=f@head['visual_projection'].double().T
   return head['logit_scale'].double().exp()*(torch.nn.functional.normalize(projected,dim=-1)*bank['texts'][index[pid]].double()).sum(-1)
  for f,key in [(f0,'base_score'),(ft,'score')]:
   error=float((score(f)-torch.tensor([r[key] for r in rs],dtype=torch.double)).abs().max())
   maximum_score_error=max(maximum_score_error,error);assert error<1e-4
  gradient=head_gradients(f0,bank['texts'][index[pid]],head);z=gradient@u
  if pid in geom['prompt_ids']:
   hc=geom['Hc'][geom['prompt_ids'].index(pid)];reference=geom['original_features'][pid].double();metric_source='Frozen training H_c'
  else:
   hc=z.T@z/len(z);reference=f0;metric_source='Post-training analysis only: original held-out student anchors; never used for fitting'
  ev,v=torch.linalg.eigh(hc);dominant=v[:,-1:];inside=delta@u;outside=delta-inside@u.T
  strong=(inside@dominant).square().sum(-1);weak=inside.square().sum(-1)-strong;outside2=outside.square().sum(-1);total=delta.square().sum(-1)
  assert torch.allclose(strong+weak+outside2,total,atol=1e-9,rtol=1e-9)
  actual=torch.tensor([r['score']-r['base_score'] for r in rs],dtype=torch.double);linear=(gradient*delta).sum(-1)
  strong_coordinates=(inside@dominant)@dominant.T
  strong_gain=(z*strong_coordinates).sum(-1)
  weak_gain=(z*(inside-strong_coordinates)).sum(-1)
  outside_gain=(gradient*outside).sum(-1)
  assert torch.allclose(strong_gain+weak_gain+outside_gain,linear,atol=1e-10,rtol=1e-9)
  variance=(reference-reference.mean(0)).square().sum(-1).mean()
  results.append({'prompt_id':pid,'metric_source':metric_source,'images':len(rs),
    'feature_drift_squared':float(total.mean()),'strong_inside_U_drift_squared':float(strong.mean()),
    'weak_inside_U_drift_squared':float(weak.clamp_min(0).mean()),'outside_U_drift_squared':float(outside2.mean()),
    'normalized_full_drift_squared':float(total.mean()/variance),'reference_variance_images':len(reference),
    'max_individual_normalized_drift_squared':float(total.max()/variance),
    'reward_gradient_energy_captured_by_U':float(z.square().sum()/gradient.square().sum()),
    'reward_gradient_energy_by_alternative_rank':{str(rank):float((gradient@global_vectors[:,:rank]).square().sum()/gradient.square().sum()) for rank in ranks},
    'top_local_trace_fraction':float(ev[-1]/ev.sum()),'actual_score_gain':float(actual.mean()),
    'linearized_score_gain':float(linear.mean()),
    'strong_inside_U_linearized_gain':float(strong_gain.mean()),
    'weak_inside_U_linearized_gain':float(weak_gain.mean()),
    'outside_U_linearized_gain':float(outside_gain.mean()),
    'linearization_remainder_rms':float((actual-linear).square().mean().sqrt())})
 fields=['feature_drift_squared','strong_inside_U_drift_squared','weak_inside_U_drift_squared','outside_U_drift_squared',
         'normalized_full_drift_squared','reward_gradient_energy_captured_by_U','actual_score_gain','linearized_score_gain','linearization_remainder_rms',
         'strong_inside_U_linearized_gain','weak_inside_U_linearized_gain','outside_U_linearized_gain']
 result={'prompts':len(results),'max_frozen_head_score_reconstruction_error':maximum_score_error,'equal_prompt_means':{key:sum(r[key] for r in results)/len(results) for key in fields},'per_prompt':results,
   'alternative_training_subspace_rank_energy':{str(rank):sum(r['reward_gradient_energy_by_alternative_rank'][str(rank)] for r in results)/len(results) for rank in ranks},
   'drift_coverage':{'fraction_prompt_means_above_one_percent':sum(r['normalized_full_drift_squared']>.01 for r in results)/len(results),
       'max_prompt_normalized_drift':max(r['normalized_full_drift_squared'] for r in results),
       'max_individual_normalized_drift':max(r['max_individual_normalized_drift_squared'] for r in results)},
   'limitations':['Weak means orthogonal to the leading local metric eigenvector within U, not mathematically unpenalized.',
      'The training drift bound applies only to checked batch/guard samples. This measures additional samples after training.',
      'Held-out variance estimates use only the available evaluation seeds and are noisier than training-bank variance estimates.',
      'Alternative subspaces use the frozen training H only. Their post-training gradient coverage is not a retrained-model comparison.']}
 Path(a.output).write_text(json.dumps(result,indent=2));print(json.dumps({k:v for k,v in result.items() if k!='per_prompt'},indent=2))
if __name__=='__main__':main()
