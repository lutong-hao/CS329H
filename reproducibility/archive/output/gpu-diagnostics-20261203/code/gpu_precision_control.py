"""Discriminate FP32 roundoff from derivative bugs using a latent-only SD1.5 objective.

No VAE or PickScore derivative is involved. The same FP32-initialized weights,
noise, conditioning and parameter-space directions are used for both precisions.
FP64 promotes those exact stored weights; it does not reload higher-quality weights.
"""
import json
import os
from pathlib import Path
import time
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import torch
from torch.utils.checkpoint import checkpoint
from distillation.config import Config
from distillation.models import StudentSampler
from distillation.numerics import strict_numerics

OUT=Path('/opt/cs329h/results/precision-control')
PROMPT='A photograph of a red panda resting on a mossy tree branch'


def write(name,data):
    OUT.mkdir(parents=True,exist_ok=True)
    p=OUT/name;tmp=p.with_suffix(p.suffix+'.tmp')
    tmp.write_text(json.dumps(data,indent=2,allow_nan=False)+'\n');tmp.replace(p)


def norm(values):
    return sum(float(x.detach().cpu().double().square().sum()) for x in values)**.5


def main():
    started=time.monotonic();deadline=started+19*60
    torch.manual_seed(329);torch.set_num_threads(4)
    cfg=Config(**json.loads(Path('results/dpo-final-2026-12-03/training/checkpoint-000250/config.json').read_text()))
    cfg.precision='fp32';cfg.student_steps=10
    rows=[];directions={};saved_outputs={};cross=[]
    with strict_numerics(True) as policy:
        total=torch.cuda.get_device_properties(0).total_memory
        torch.cuda.set_per_process_memory_fraction(min(.9,20e9/total))
        student=StudentSampler(cfg,trainable=True)
        condition32=student.conditioning(PROMPT).detach().cpu()
        noise32=student.noise(329).detach().cpu()
        student.pipe.vae.to('cpu');student.pipe.text_encoder.to('cpu')
        # These modules are irrelevant to this latent-only objective; release host copies too.
        student.pipe.vae=None;student.pipe.text_encoder=None;student.pipe.safety_checker=None
        torch.cuda.empty_cache()
        cotangent=torch.randn(noise32.shape,generator=torch.Generator().manual_seed(771),dtype=torch.float64)
        cotangent/=cotangent.norm();cotangent=cotangent.cuda()
        base_params=[p.detach().cpu().clone() for p in student.parameters()]
        write('provenance.json',dict(scope=__doc__,prompt=PROMPT,seed=329,config=cfg.to_dict(),torch=torch.__version__,gpu=torch.cuda.get_device_name(),numerical_policy=policy,memory_cap_bytes=20e9,time_cap_seconds=19*60,
            objective='Float64 accumulation of terminal latent dot fixed float64 unit cotangent; no image clipping, VAE or PickScore.',
            cases='single_first: only first DDIM step at t901; full10: all ten DDIM steps.',
            direction='Each case uses its FP32 analytic parameter gradient normalized once in float64; that same direction is reused in FP64.',
            coefficient_policy='Existing DDIMScheduler.step in both precisions; schedule constants are unchanged.'))
        for precision,dtype in [('fp32',torch.float32),('fp64',torch.float64)]:
            if time.monotonic()>deadline:break
            student.pipe.unet.to(dtype=dtype)
            params=student.parameters()
            with torch.no_grad():
                for p,b in zip(params,base_params):p.copy_(b.to(p))
            condition=condition32.to(device='cuda',dtype=dtype)
            noise=noise32.to(device='cuda',dtype=dtype)
            timesteps=student.scheduler.timesteps

            def rollout(number,grad):
                z=noise.clone()*student.scheduler.init_noise_sigma
                with torch.set_grad_enabled(grad):
                    for t in timesteps[:number]:
                        def predict(latent,timestep=t):
                            model_input=student.scheduler.scale_model_input(torch.cat([latent,latent]),timestep)
                            # Deliberately bypass StudentSampler._predict autocast policy.
                            prediction=student.pipe.unet(model_input,timestep,encoder_hidden_states=condition,return_dict=False)[0]
                            uncond,cond=prediction.chunk(2)
                            return uncond+cfg.student_guidance*(cond-uncond)
                        prediction=checkpoint(predict,z,use_reentrant=False) if grad else predict(z)
                        z=student.scheduler.step(prediction,t,z,eta=0.,return_dict=False)[0]
                    scalar=(z.double()*cotangent).sum()
                return scalar,z

            for case,number,epsilons in [('single_first',1,[1e-3,1e-4,1e-5,1e-6]),('full10',10,[1e-5,1e-6,1e-7,1e-8])]:
                if time.monotonic()>deadline:break
                tick=time.monotonic();torch.cuda.reset_peak_memory_stats()
                loss,z=rollout(number,True)
                baseline_grad=z.detach().cpu().double()
                grads=torch.autograd.grad(loss,params,allow_unused=True)
                grads=[torch.zeros_like(p,device='cpu',dtype=torch.float64) if g is None else g.detach().cpu().double() for p,g in zip(params,grads)]
                assert all(torch.isfinite(g).all() for g in grads)
                if case not in directions:
                    size=norm(grads);directions[case]=[g/size for g in grads]
                direction=[d.to(p) for p,d in zip(params,directions[case])]
                analytic=sum(float((g*d.detach().cpu().double()).sum()) for g,d in zip(grads,direction))
                gradient_norm=norm(grads)
                direction_norm=norm(direction)
                del loss,z,grads
                with torch.no_grad():
                    base,base_z=rollout(number,False)
                    repeat,repeat_z=rollout(number,False)
                base_cpu=base_z.detach().cpu().double()
                row=dict(precision=precision,case=case,steps=number,analytic_derivative=analytic,gradient_norm=gradient_norm,
                    cosine_to_fp32_gradient=analytic/max(gradient_norm*direction_norm,1e-30),
                    no_grad_baseline=float(base),repeat_loss_difference=float((repeat-base).abs()),
                    grad_vs_no_grad_output_max_abs=float((baseline_grad-base_cpu).abs().max()),
                    grad_vs_no_grad_output_l2=float((baseline_grad-base_cpu).norm()),records=[])
                del base_z,repeat_z,base,repeat,baseline_grad
                saved_outputs[precision,case,0.]=base_cpu
                if precision=='fp64':
                    baseline_difference=base_cpu-saved_outputs['fp32',case,0.]
                    row['baseline_fp32_vs_fp64_l2']=float(baseline_difference.norm())
                    row['baseline_fp32_vs_fp64_max_abs']=float(baseline_difference.abs().max())
                originals=[p.detach().clone() for p in params]
                try:
                    for epsilon in epsilons:
                        if time.monotonic()>deadline:break
                        values=[];disp=[];outputs=[]
                        for sign in [1.,-1.]:
                            with torch.no_grad():
                                err2=0.;actual2=0.;projection=0.
                                for p,b,d in zip(params,originals,direction):
                                    p.copy_(b+sign*epsilon*d)
                                    actual=p.detach().double()-b.double();expected=sign*epsilon*d.double()
                                    err2+=float((actual-expected).square().sum());actual2+=float(actual.square().sum())
                                    projection+=float((actual*d.double()).sum())
                                value,out=rollout(number,False)
                                values.append(float(value));outputs.append(out.detach().cpu().double())
                                disp.append(dict(l2=actual2**.5,relative_error=err2**.5/epsilon,signed_projection=projection))
                                del value,out
                        fd=(values[0]-values[1])/(2*epsilon)
                        record=dict(epsilon=epsilon,plus=values[0],minus=values[1],central_difference=fd,
                            relative_error=abs(fd-analytic)/max(abs(fd),abs(analytic),1e-30),displacements=disp,
                            plus_response_l2=float((outputs[0]-base_cpu).norm()),minus_response_l2=float((outputs[1]-base_cpu).norm()),
                            symmetric_midpoint_shift_l2=float(((outputs[0]+outputs[1])*.5-base_cpu).norm()))
                        row['records'].append(record)
                        for sign,out in zip([1.,-1.],outputs):
                            saved_outputs[precision,case,sign*epsilon]=out
                            if precision=='fp64':
                                fp32_response=saved_outputs['fp32',case,sign*epsilon]-saved_outputs['fp32',case,0.]
                                fp64_response=out-base_cpu
                                cross.append(dict(case=case,epsilon=sign*epsilon,
                                    response_fp32_l2=float(fp32_response.norm()),response_fp64_l2=float(fp64_response.norm()),
                                    response_disagreement_relative_to_fp64=float((fp32_response-fp64_response).norm()/fp64_response.norm().clamp_min(1e-30))))
                        row.update(seconds=time.monotonic()-tick,peak_gpu_bytes=torch.cuda.max_memory_allocated())
                        write('records.json',rows+[row]);write('precision-response-comparison.json',cross)
                        print(json.dumps(dict(precision=precision,case=case,epsilon=epsilon,analytic=analytic,fd=fd,relative_error=record['relative_error'],seconds=row['seconds'])),flush=True)
                finally:
                    with torch.no_grad():
                        for p,b in zip(params,originals):p.copy_(b)
                del originals,direction
                row.update(seconds=time.monotonic()-tick,peak_gpu_bytes=torch.cuda.max_memory_allocated())
                rows.append(row);write('records.json',rows)
                assert row['peak_gpu_bytes']<20e9
        complete=len(rows)==4 and all(len(r['records'])==4 for r in rows)
        write('complete.json',dict(status='complete' if complete else 'time_limit_partial',seconds=time.monotonic()-started,cases=len(rows),base_weight_precision='FP32-stored values promoted exactly; this is an arithmetic precision control.'))

if __name__=='__main__':
    try:main()
    except Exception as error:
        write('error.json',dict(type=type(error).__name__,message=str(error)))
        raise
