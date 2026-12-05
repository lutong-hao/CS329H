"""Audit how accepted gradient spikes contribute to Adam's second-moment trace."""
import json
from pathlib import Path
import torch
HERE=Path(__file__).resolve().parent
def main():
 root=HERE/'collected/main512/gated_local';history=json.loads((root/'history.json').read_text())
 checkpoint=torch.load(root/'checkpoint.pt',map_location='cpu',weights_only=False);assert checkpoint['step']+1==len(history)
 accepted=[r for r in history if r['accepted_scale'] is not None]
 betas={tuple(g['betas']) for g in checkpoint['optimizer']['param_groups']};assert len(betas)==1
 beta2=next(iter(betas))[1];contributions=[]
 for i,row in enumerate(accepted):
  norm=row['gradient_norm'];clipped=norm*min(1.,1./(norm+1e-6))
  contributions.append({'update':row['step']+1,'raw_gradient_norm':norm,
    'second_moment_trace_contribution':(1-beta2)*beta2**(len(accepted)-i-1)*clipped**2})
 predicted=sum(r['second_moment_trace_contribution'] for r in contributions)
 actual=sum(float(state['exp_avg_sq'].double().sum()) for state in checkpoint['optimizer']['state'].values())
 error=abs(actual-predicted)/actual;assert error<1e-4
 for r in contributions:r['fraction_of_final_second_moment_trace']=r['second_moment_trace_contribution']/predicted
 result={'updates':len(history),'accepted':len(accepted),'beta2':beta2,'actual_second_moment_trace':actual,
   'reconstructed_trace_relative_error':error,'contributions':contributions,
   'largest_contribution':max(contributions,key=lambda r:r['fraction_of_final_second_moment_trace']),
   'limitations':['Trace aggregates all parameter coordinates; it does not establish the same effective learning-rate reduction in every coordinate.',
     'This is an optimizer-state diagnostic, not an ablation showing that clipping individual image gradients improves preference.',
     'Rejected proposals do not advance moments; accepted backtracking scales parameter movement but retains the observed gradient in moments.']}
 (HERE/'optimizer-concentration.json').write_text(json.dumps(result,indent=2)+'\n')
 print(json.dumps({k:v for k,v in result.items() if k!='contributions'},indent=2))
if __name__=='__main__':main()
