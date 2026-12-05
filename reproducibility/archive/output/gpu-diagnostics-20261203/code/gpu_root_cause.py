"""Isolate local derivative correctness, forward modes, and reward ascent.

Fresh zero-output SD1.5 rank-8 adapter only. Candidate steps are measured on
same images used for gradients: these are local optimization diagnostics, not
held-out preference-quality claims. No updates are retained between probes.
"""
import gc
import json
import os
from pathlib import Path
import time
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import torch
from distillation.config import Config
from distillation.models import StudentSampler, PickScoreFeatures
from distillation.numerics import strict_numerics
from distillation.probe import vector_statistics
from gpu_fitting_control import PROMPTS, frozen_hash

OUT=Path('/opt/cs329h/results/root-cause')
EPS=[1e-6,1e-5,1e-4,1e-3,1e-2]

def save(name,value):
    temp=OUT/(name+'.tmp');temp.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n');temp.replace(OUT/name)

def dot(a,b):
    return sum(float((x.detach().cpu().double()*y.detach().cpu().double()).sum()) for x,y in zip(a,b))

def unit(values):
    norm=vector_statistics(values)['l2']
    if not norm>0:raise ValueError('zero direction')
    return [x/norm for x in values],norm

class Capture:
    def __init__(self):self.tensors={}
    def record(self,name,tensor):self.tensors[name]=tensor


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(4);torch.manual_seed(329)
    cfg=Config(**json.loads(Path('results/dpo-final-2026-12-03/training/checkpoint-000250/config.json').read_text()))
    assert cfg.student_steps==10 and cfg.precision=='fp32', 'This probe is calibrated for the production FP32 10-step sampler'
    cfg.activation_checkpointing=True
    start=time.monotonic()
    with strict_numerics(True) as policy:
        student=StudentSampler(cfg,trainable=True);reward=PickScoreFeatures(cfg)
        params=student.parameters();originals=[p.detach().clone() for p in params]
        base_hash=frozen_hash(student)
        cond=student.conditioning(PROMPTS[0]);text=reward.encode_text([PROMPTS[0]])
        modes=[];updates=[];stages=[];grad_records=[]
        save('provenance.json',dict(scope=__doc__,config=cfg.to_dict(),numerics=policy,
             gpu=torch.cuda.get_device_name(),torch=torch.__version__,base_sha256=base_hash,
             prompt=PROMPTS[0],seeds=[329,330],guidance=[7.5,3.],epsilons=EPS))

        def restore():
            with torch.no_grad():
                for p,o in zip(params,originals):p.copy_(o)

        def set_delta(direction,delta):
            with torch.no_grad():
                for p,o,d in zip(params,originals,direction):p.copy_(o+delta*d.to(p))

        def terminal(latents):
            image=(student.pipe.vae.decode(latents.float()/student.pipe.vae.config.scaling_factor,return_dict=False)[0]/2+.5).clamp(0,1)
            return reward.score(reward.encode_images(image),text).mean()

        def forward_score(noise,mode):
            # Graph-free is an independently implemented inference trajectory.
            # Production-no-grad matches the earlier FD closure's mixed context:
            # sampler internally enables grads, while PickScore runs under no_grad.
            if mode=='graph_free':
                with torch.no_grad():
                    z=noise.detach().clone()*student.scheduler.init_noise_sigma
                    for t in student.scheduler.timesteps:
                        e=student._predict(z,cond,t)
                        z=student.scheduler.step(e,t,z,eta=0.,return_dict=False)[0]
                    value=terminal(z)
            elif mode=='production_no_grad':
                with torch.no_grad():
                    image=student.sample(noise,cond,len(student.scheduler.timesteps))
                    value=reward.score(reward.encode_images(image),text).mean()
            elif mode=='production_grad':
                with torch.enable_grad():
                    image=student.sample(noise,cond,len(student.scheduler.timesteps))
                    value=reward.score(reward.encode_images(image),text).mean()
            else:raise ValueError(mode)
            result=float(value.detach())
            del value
            if mode!='graph_free':del image
            return result

        def local_stage_checks(capture,adjoints,full_direction,noise):
            # Scalar centering and double reduction remove cancellation from
            # subtracting two large projected sums. The network remains FP32.
            for index in [0,5,9]:
                t=student.scheduler.timesteps[index]
                z=capture[f'denoise/{index:02d}/input'].detach().clone()
                y0=capture[f'denoise/{index:02d}/output'].detach().clone()
                c=adjoints[index].detach().clone();c=c/c.norm()
                def step(x):
                    e=student._predict(x,cond,t)
                    return student.scheduler.step(e,t,x,eta=0.,return_dict=False)[0]
                z.requires_grad_(True)
                y=step(z);value=((y-y0).double()*c.double()).sum()
                gs=torch.autograd.grad(value,params+[z],allow_unused=True)
                parameter_gradient=[torch.zeros_like(p,device='cpu') if g is None else g.detach().cpu() for p,g in zip(params,gs[:-1])]
                latent_gradient=gs[-1].detach();zd=latent_gradient/latent_gradient.norm()
                expected_parameter=dot(parameter_gradient,full_direction)
                expected_latent=float(latent_gradient.double().norm())
                del y,value,gs
                z=z.detach()
                for kind,expected,epsilons in [('parameter',expected_parameter,EPS),('latent',expected_latent,[1e-5,1e-4,1e-3,1e-2])]:
                    for eps in epsilons:
                        values=[]
                        try:
                            for sign in [1,-1]:
                                if kind=='parameter':set_delta(full_direction,sign*eps);x=z
                                else:x=z+sign*eps*zd
                                with torch.no_grad():values.append(float(((step(x)-y0).double()*c.double()).sum()))
                        finally:restore()
                        fd=(values[0]-values[1])/(2*eps)
                        row=dict(stage='denoiser_step',guidance=cfg.student_guidance,seed=329,step=index,timestep=int(t),direction=kind,
                             epsilon=eps,analytic=expected,central_difference=fd,
                             relative_error=abs(fd-expected)/max(abs(fd),abs(expected),1e-12),
                             centered_plus=values[0],centered_minus=values[1],projection='unit frozen output adjoint; double reduction')
                        stages.append(row)
                save('stages.json',stages)
                print(json.dumps(dict(event='local_stage_complete',step=index)),flush=True)
                del z,y0,c,parameter_gradient,latent_gradient,zd
            z=capture['denoise/09/output'].detach().clone().requires_grad_(True)
            value=terminal(z);zg=torch.autograd.grad(value,z)[0].detach();direction=zg/zg.norm();expected=float(zg.double().norm());del value
            z=z.detach()
            for eps in [1e-5,1e-4,1e-3,1e-2]:
                with torch.no_grad():values=[float(terminal(z+sign*eps*direction)) for sign in [1,-1]]
                fd=(values[0]-values[1])/(2*eps)
                stages.append(dict(stage='decoder_pickscore',guidance=cfg.student_guidance,seed=329,direction='terminal_latent_gradient',epsilon=eps,
                    analytic=expected,central_difference=fd,relative_error=abs(fd-expected)/max(abs(fd),abs(expected),1e-12)))
            save('stages.json',stages)

        try:
            for guidance in [7.5,3.]:
                cfg.student_guidance=guidance
                for seed in [329,330]:
                    noise=student.noise(seed);gradients={};captures=None;adjoints=None
                    for horizon in [10,2]:
                        restore();cap=Capture();prefix=student.freeze_prefix(noise,cond,horizon)
                        image=student.sample(noise,cond,horizon,trace=cap,prefix=prefix)
                        score=reward.score(reward.encode_images(image),text).mean()
                        extras=[cap.tensors[f'denoise/{i:02d}/output'] for i in range(10)] if horizon==10 else []
                        raw=torch.autograd.grad(score,params+extras,allow_unused=True)
                        values=[torch.zeros_like(p,device='cpu') if g is None else g.detach().cpu() for p,g in zip(params,raw[:len(params)])]
                        direction,norm=unit(values);gradients[horizon]=dict(values=values,direction=direction,norm=norm,score=float(score.detach()))
                        if horizon==10 and guidance==7.5 and seed==329:
                            captures={k:v.detach().clone() for k,v in cap.tensors.items()}
                            adjoints=[g.detach().clone() for g in raw[len(params):]]
                        del raw,image,score,cap,extras,prefix
                        gc.collect()
                        grad_records.append(dict(guidance=guidance,seed=seed,horizon=horizon,gradient_norm=norm,score=gradients[horizon]['score']))
                        save('gradients.json',grad_records)
                    if captures is not None:
                        local_stage_checks(captures,adjoints,gradients[10]['direction'],noise)
                        del captures,adjoints
                    restore();baseline=forward_score(noise,'graph_free')
                    baseline_repeated=forward_score(noise,'graph_free')
                    full=gradients[10]['values']
                    for horizon in [10,2]:
                        direction=gradients[horizon]['direction'];analytic=dot(full,direction)
                        for eps in EPS:
                            plusminus=[]
                            try:
                                for sign in [1,-1]:
                                    set_delta(direction,sign*eps)
                                    plusminus.append(forward_score(noise,'graph_free'))
                            finally:restore()
                            fd=(plusminus[0]-plusminus[1])/(2*eps)
                            updates.append(dict(guidance=guidance,seed=seed,direction_horizon=horizon,
                                epsilon=eps,baseline=baseline,baseline_repeat=baseline_repeated,
                                plus_score=plusminus[0],minus_score=plusminus[1],reward_gain=plusminus[0]-baseline,
                                analytic_full_directional_derivative=analytic,predicted_gain=eps*analytic,
                                central_difference=fd,fd_relative_error=abs(fd-analytic)/max(abs(fd),abs(analytic),1e-12),
                                forward_mode='graph_free',scope='In-sample local ascent; not held-out generalization'))
                        save('updates.json',updates)
                    if seed==329:
                        direction=gradients[10]['direction']
                        for eps in [0.,1e-6,1e-4,1e-3]:
                            try:
                                set_delta(direction,eps)
                                scores={m:forward_score(noise,m) for m in ['graph_free','production_no_grad','production_grad']}
                            finally:restore()
                            modes.append(dict(guidance=guidance,seed=seed,epsilon=eps,scores=scores,
                                score_span=max(scores.values())-min(scores.values())))
                        save('forward-modes.json',modes)
                    print(json.dumps(dict(event='configuration_complete',guidance=guidance,seed=seed,baseline=baseline,
                        full_gradient_norm=gradients[10]['norm'],suffix_gradient_norm=gradients[2]['norm'],seconds=time.monotonic()-start)),flush=True)
                    del gradients,noise
                    torch.cuda.empty_cache()
            assert frozen_hash(student)==base_hash,'Frozen base changed'
            assert all(torch.equal(p.detach(),o) for p,o in zip(params,originals)),'Adapter not restored'
            save('complete.json',dict(seconds=time.monotonic()-start,base_unchanged=True,adapter_restored=True,
                 stage_checks=len(stages),update_checks=len(updates),forward_mode_checks=len(modes),
                 peak_gpu_gb=torch.cuda.max_memory_allocated()/1e9))
        finally:restore()

if __name__=='__main__':main()
