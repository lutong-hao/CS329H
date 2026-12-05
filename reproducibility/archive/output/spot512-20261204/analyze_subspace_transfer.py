"""Post-training-design diagnostic of training-fitted U on cached development features.
No model update or rank selection; all fits exclude every development prompt.
"""
import json,time
from pathlib import Path
import numpy as np
import torch
from analyze_geometry_stability import head_gradients,weighted_h
HERE=Path(__file__).resolve().parent
torch.set_num_threads(4)
def main():
 start=time.monotonic();load=lambda p:torch.load(p,map_location='cpu',weights_only=False)
 geometry=load(HERE/'collected/main512/geometry.pt');bank=load(HERE/'collected/spot512/conditioning.pt');head=load(HERE/'collected/spot512/reward-head.pt')
 ids=geometry['prompt_ids'];index={r['prompt_id']:i for i,r in enumerate(bank['prompts'])}
 matrices=[];development=[]
 for pid in ids:
  assert bank['prompts'][index[pid]]['split']=='train'
  text=bank['texts'][index[pid]]
  gt=head_gradients(geometry['teacher_features'][pid],text,head)
  gs=head_gradients(geometry['original_features'][pid],text,head)
  matrices.append(weighted_h(gt,gs))
 train=torch.stack(matrices);del matrices
 for prompt in bank['prompts']:
  if prompt['split']!='heldout':continue
  pid=prompt['prompt_id'];assert pid not in ids
  features=torch.cat([load(HERE/f'collected/spot512/cache/{pid}/{j:03d}.pt')['feature'] for j in range(4)])
  gradient=head_gradients(features,bank['texts'][index[pid]],head)
  development.append(gradient)
 assert len(development)==96
 dev=torch.cat(development);dev_gram=dev.T@dev/len(dev)
 reference=train.double().mean(0);error=float((reference-geometry['H']).norm()/geometry['H'].norm());assert error<1e-4
 rng=np.random.default_rng(20261204329);ranks=[16,32,64,128,256];rows=[]
 for count in [16,32,64,128]:
  for repeat in range(8 if count<128 else 1):
   chosen=np.sort(rng.choice(len(ids),count,replace=False));fit=train[chosen].double().mean(0)
   values,vectors=torch.linalg.eigh(fit);vectors=vectors.flip(1)
   for rank in ranks:
    u=vectors[:,:rank]
    per_prompt=[float((g@u).square().sum()/g.square().sum()) for g in development]
    rows.append({'training_prompts':count,'repeat':repeat,'rank':rank,
     'fit_energy_fraction':float(values[-rank:].sum()/values.sum()),
     'development_equal_prompt_energy_fraction':float(np.mean(per_prompt)),
     'development_energy_weighted_fraction':float(torch.trace(u.T@dev_gram@u)/torch.trace(dev_gram)),
     'selected_training_prompt_ids':[ids[i] for i in chosen]})
   print(json.dumps({'training_prompts':count,'repeat':repeat,'seconds':time.monotonic()-start}),flush=True)
 summary=[]
 for count in [16,32,64,128]:
  for rank in ranks:
   subset=[r for r in rows if r['training_prompts']==count and r['rank']==rank]
   metric=[r['development_equal_prompt_energy_fraction'] for r in subset]
   summary.append({'training_prompts':count,'rank':rank,'repeats':len(subset),'mean_development_energy_fraction':float(np.mean(metric)),
      'min':float(np.min(metric)),'max':float(np.max(metric)),'mean_fit_energy_fraction':float(np.mean([r['fit_energy_fraction'] for r in subset]))})
 result={'summary':summary,'repeats':rows,'head_reconstruction_relative_error':error,'seconds':time.monotonic()-start,
  'limitations':['Post-design CPU coverage diagnostic, not a training comparison or held-out-based rank selection.',
   'Each fit uses only training prompts; development uses four original SD1.5 image features per prompt, without teacher images.',
   'Min/max describe eight random training subsets, not confidence intervals for population performance.',
   'Ranks above the number of prompts often include tiny-eigenvalue directions. High fit coverage alone does not establish transfer.',
   'These96 development prompts were used in earlier investigations and are not an untouched final benchmark.']}
 (HERE/'subspace-transfer.json').write_text(json.dumps(result,indent=2)+'\n')
 print(json.dumps({'summary':summary,'seconds':result['seconds']},indent=2))
if __name__=='__main__':main()
