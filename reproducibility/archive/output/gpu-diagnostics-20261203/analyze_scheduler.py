"""Exact DDIM partial derivatives with independent denoiser outputs, CPU only."""
from pathlib import Path
import hashlib
import json
import math
import torch
from diffusers import DDIMScheduler

ROOT=Path(__file__).resolve().parent
config=json.loads((ROOT/'scheduler_config.json').read_text())
s=DDIMScheduler.from_config(config);s.set_timesteps(10)
rows=[]
for t in s.timesteps:
    previous=int(t)-s.config.num_train_timesteps//s.num_inference_steps
    alpha=float(s.alphas_cumprod[t])
    prev_alpha=float(s.alphas_cumprod[previous]) if previous>=0 else float(s.final_alpha_cumprod)
    a=math.sqrt(prev_alpha/alpha)
    b=math.sqrt(1-prev_alpha)-a*math.sqrt(1-alpha)
    x=torch.zeros(1,4,2,2,requires_grad=True)
    eps=torch.zeros_like(x,requires_grad=True)
    value=s.step(eps,t,x,eta=0,return_dict=False)[0]
    dx,de=torch.autograd.grad(value.sum(),[x,eps])
    assert torch.allclose(dx,torch.full_like(x,a),rtol=1e-6)
    assert torch.allclose(de,torch.full_like(eps,b),rtol=1e-6,atol=1e-7)
    rows.append(dict(timestep=int(t),previous_timestep=previous,alpha=alpha,previous_alpha=prev_alpha,
        direct_latent_coefficient=a,epsilon_coefficient=b))
for i,row in enumerate(rows):
    row['terminal_latent_partial_wrt_independent_epsilon']=row['epsilon_coefficient']*math.prod(r['direct_latent_coefficient'] for r in rows[i+1:])
epsilons=[torch.ones(1,requires_grad=True) for _ in rows]
latent=torch.ones(1,requires_grad=True);initial=latent
for row,eps in zip(rows,epsilons):
    latent=row['direct_latent_coefficient']*latent+row['epsilon_coefficient']*eps
partials=torch.autograd.grad(latent.sum(),[initial]+epsilons)
for measured,row in zip(partials[1:],rows):
    assert math.isclose(float(measured),row['terminal_latent_partial_wrt_independent_epsilon'],rel_tol=2e-6)
result=dict(scope=__doc__,formula='J_step = a*I + b*J_cfg; J_cfg = (1-w)*J_unconditional + w*J_conditional',
    steps=rows,source_revision='451f4fe16113bff5a5d2269ed5ad43b0592e9a14',scheduler_config_sha256=hashlib.sha256((ROOT/'scheduler_config.json').read_bytes()).hexdigest(),
    direct_latent_product_by_suffix={str(k):math.prod(r['direct_latent_coefficient'] for r in rows[-k:]) for k in [1,2,4,8,10]},
    first_vs_last_independent_epsilon_influence_ratio=abs(rows[0]['terminal_latent_partial_wrt_independent_epsilon']/rows[-1]['terminal_latent_partial_wrt_independent_epsilon']),
    guidance=7.5,cpu_partial_derivatives_verified=True,
    caveat='Holding epsilon outputs independent removes denoiser feedback. These numbers are not the actual generator Jacobian or LoRA gradient. They explain why raw gradient norms across suffix lengths need careful interpretation.')
(ROOT/'scheduler-gradient-analysis.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(result,indent=2))
