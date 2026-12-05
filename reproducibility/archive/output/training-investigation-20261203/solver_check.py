"""Check actual reconstructed OT feature gradients against finite differences."""
import json,math
import torch
from geomloss import SamplesLoss
from investigate import ROOT,HERE,read_rows,recover,summary

torch.set_num_threads(2)
rows=read_rows(next(ROOT.glob('public1k64-pres1e-2-*/evaluation.jsonl.gz')))[::4]
results=[]
for row in rows:
    q,ids,_,_=recover(row);teacher=q[ids['teacher']];original=q[ids['original']]
    record=dict(prompt_id=row['prompt_id'],settings={});grads={}
    for scaling in [.8,.95,.99]:
        solver=SamplesLoss('sinkhorn',p=2,blur=math.sqrt(.05),scaling=scaling,debias=True,backend='tensorized')
        x=original.clone().requires_grad_(True);v=solver(x,teacher);g=torch.autograd.grad(v,x)[0];grads[scaling]=g
        direction=g/g.norm();analytic=float(g.norm())
        fds=[]
        for h in [1e-3,1e-4,1e-5]:
            fd=float((solver(original+h*direction,teacher)-solver(original-h*direction,teacher))/(2*h))
            fds.append(dict(h=h,fd=fd,analytic=analytic,relative_error=abs(fd-analytic)/max(abs(fd),analytic,1e-30)))
        record['settings'][str(scaling)]=dict(value=float(v),finite_differences=fds)
    record['default_vs_high_accuracy_gradient_relative_error']=float((grads[.8]-grads[.99]).norm()/grads[.99].norm())
    record['default_vs_high_accuracy_gradient_cosine']=float(torch.nn.functional.cosine_similarity(grads[.8].flatten(),grads[.99].flatten(),dim=0))
    results.append(record)
result=dict(prompts=len(results),scope='Feature-space checks only. Does not test diffusion/LoRA backpropagation.',
    gradient_relative_error=summary([r['default_vs_high_accuracy_gradient_relative_error'] for r in results]),
    gradient_cosine=summary([r['default_vs_high_accuracy_gradient_cosine'] for r in results]),
    finite_difference_relative_error={str(s):summary([r['settings'][str(s)]['finite_differences'][1]['relative_error'] for r in results]) for s in [.8,.95,.99]},records=results)
(HERE/'solver-check.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps({k:v for k,v in result.items() if k!='records'},indent=2))
