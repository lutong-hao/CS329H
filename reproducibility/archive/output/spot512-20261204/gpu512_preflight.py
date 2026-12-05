"""Bounded512px timing, forward equivalence, and directional derivative checks.
No teacher generation. FD for tail2 holds the prefix fixed, and is explicitly
not a finite difference of the complete shared-parameter generation map.
"""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import time,json,hashlib,traceback
from pathlib import Path
import torch
from distillation.config import Config
from distillation.models import StudentSampler,PickScoreFeatures
from distillation.numerics import strict_numerics,numerics_settings
from gpu_ot_comparison import flat

OUT=Path('/opt/cs329h/results/preflight');OUT.mkdir(parents=True,exist_ok=True)
def save(name,x):
    p=OUT/name;t=p.with_suffix(p.suffix+'.tmp');t.write_text(json.dumps(x,indent=2,allow_nan=False));t.replace(p)
def log(x):print(json.dumps(x,allow_nan=False),flush=True)
def main():
    cfg=Config(**json.loads(Path('results/dpo-final-2026-12-03/training/checkpoint-000250/config.json').read_text()))
    cfg.student_resolution=512;cfg.student_steps=10;cfg.gradient_steps=2
    cfg.precision='fp32';cfg.strict_numerics=True;cfg.activation_checkpointing=True
    torch.manual_seed(329);torch.set_num_threads(4)
    manifest=json.loads(Path('/opt/cs329h/ot-data/teacher-manifest.json').read_text())
    started=time.monotonic();records=[]
    with strict_numerics(True):
        torch.use_deterministic_algorithms(True,warn_only=False)
        log({'event':'loading_models'})
        student=StudentSampler(cfg,trainable=True);reward=PickScoreFeatures(cfg)
        params=student.parameters();initial=[p.detach().clone() for p in params]
        prompts=[manifest['prompts'][i]['prompt'] for i in [0,1]]
        conditions=[student.conditioning(p) for p in prompts];texts=reward.encode_text(prompts)
        student.pipe.text_encoder.to('cpu');torch.cuda.empty_cache()
        save('config.json',cfg.to_dict())
        save('environment.json',{'gpu':torch.cuda.get_device_name(),'torch':torch.__version__,'numerics':numerics_settings()})
        for i in range(2):
            noise=student.noise(329512+i)
            tick=time.monotonic()
            with torch.no_grad():
                image=student.sample(noise,conditions[i],0,checkpointing=False)
                feature=reward.encode_images(image,checkpointing=False).detach()
            forward_seconds=time.monotonic()-tick
            cot=-reward.gradients(feature,texts[i:i+1])
            torch.save({'feature':feature.cpu(),'noise':noise.cpu(),'cotangent':cot.cpu()},OUT/f'case{i}.pt')
            for horizon in [2,10]:
                prefix=student.freeze_prefix(noise,conditions[i],horizon)
                torch.cuda.reset_peak_memory_stats();tick=time.monotonic()
                im=student.sample(noise,conditions[i],horizon,checkpointing=True)
                f=reward.encode_images(im,checkpointing=True)
                error=float((f.detach()-feature).abs().max())
                if error!=0:raise RuntimeError('Graph/no-graph feature mismatch: '+str(error))
                gradients=torch.autograd.grad(f,params,grad_outputs=cot,allow_unused=True)
                g=flat(gradients,params);norm=float(g.double().norm());direction=g/norm
                elapsed=time.monotonic()-tick;peak=torch.cuda.max_memory_allocated()/1e9
                del im,f,gradients
                pieces=[q.reshape(p.shape).to(p.device) for q,p in zip(direction.split([p.numel() for p in params]),params)]
                for p in params:p.requires_grad_(False)
                rows=[]
                for h in [1e-4,1e-5,1e-6,1e-7]:
                    values=[];actual=[]
                    for sign in [-1,1]:
                        with torch.no_grad():
                            for p,p0,v in zip(params,initial,pieces):p.copy_(p0+sign*h*v)
                            actual.append(flat([p-p0 for p,p0 in zip(params,initial)],params))
                        # Frozen-prefix FD agrees with the truncated derivative;
                        # for full10 the prefix is simply the initial noise.
                        im=student.sample(noise,conditions[i],horizon,checkpointing=False,prefix=prefix)
                        with torch.no_grad():v=float((reward.encode_images(im,checkpointing=False)*cot).double().sum())
                        values.append(v);del im
                    predicted=float(g.double()@(actual[1]-actual[0]).double())
                    observed=values[1]-values[0]
                    rows.append({'h':h,'predicted_difference':predicted,'observed_difference':observed,
                                 'relative_error':abs(observed-predicted)/max(abs(predicted),1e-30)})
                    with torch.no_grad():
                        for p,p0 in zip(params,initial):p.copy_(p0)
                for p in params:p.requires_grad_(True)
                row={'case':i,'gradient_steps':horizon,'forward_steps':10,'resolution':512,
                     'forward_seconds':forward_seconds,'vjp_seconds':elapsed,'peak_gpu_gb':peak,
                     'feature_replay_error':error,'gradient_norm':norm,'finite_differences':rows,
                     'derivative_scope':'Frozen prefix for tail2; full generation for full10'}
                records.append(row);save('results.json',records);log(row)
        save('complete.json',{'seconds':time.monotonic()-started,'cases':len(records),'config':cfg.to_dict()})
if __name__=='__main__':
    try:main()
    except BaseException as e:
        save('failure.json',{'error':str(e),'traceback':traceback.format_exc()});raise
