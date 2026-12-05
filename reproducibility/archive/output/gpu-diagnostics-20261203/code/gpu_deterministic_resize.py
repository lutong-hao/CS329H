"""Repeated first-gradient and Adam-step control for CUDA vs CPU AA resize.

CPU interpolation remains differentiable: GPU -> CPU -> GPU copies retain the
image gradient. No detach, PIL, rescaling, or reward-model change is introduced.
The CPU path uses the same bicubic, antialias, crop, and normalization settings.
"""
import hashlib
import json
import os
from pathlib import Path
import time
import types
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import torch
import torch.nn.functional as F
from distillation.config import Config
from distillation.models import StudentSampler, PickScoreFeatures
from distillation.numerics import strict_numerics
from distillation.probe import vector_statistics
from gpu_fitting_control import PROMPTS, frozen_hash

OUT=Path('/opt/cs329h/results/deterministic-resize')

def save(name,data):
    t=OUT/(name+'.tmp');t.write_text(json.dumps(data,indent=2,allow_nan=False)+'\n');t.replace(OUT/name)

def stats_compare(values,reference):
    norm=vector_statistics(reference)['l2'];norm2=vector_statistics(values)['l2']
    diff=vector_statistics([a-b for a,b in zip(values,reference)])['l2']
    dot=sum(float((a.double()*b.double()).sum()) for a,b in zip(values,reference))
    total=sum(x.numel() for x in values)
    return dict(exact=all(torch.equal(a,b) for a,b in zip(values,reference)),
        relative_l2_error=diff/max(norm,1e-30),difference_l2=diff,
        cosine=dot/max(norm*norm2,1e-30),
        differing_element_fraction=sum(int(torch.count_nonzero(a!=b)) for a,b in zip(values,reference))/total,
        differing_sign_fraction=sum(int(torch.count_nonzero(torch.sign(a)!=torch.sign(b))) for a,b in zip(values,reference))/total)

def digest(values):
    h=hashlib.sha256()
    for x in values:h.update(x.contiguous().numpy().tobytes())
    return h.hexdigest()

def cpu_preprocess(self,images):
    h,w=images.shape[-2:]
    size=(self.resize,int(self.resize*w/h)) if h<=w else (int(self.resize*h/w),self.resize)
    original_device=images.device
    x=F.interpolate(images.float().to('cpu'),size=size,mode='bicubic',align_corners=False,antialias=True).to(original_device)
    ch,cw=self.crop;top,left=(size[0]-ch)//2,(size[1]-cw)//2
    return (x[:,:,top:top+ch,left:left+cw]-self.mean)/self.std

def main():
    OUT.mkdir(parents=True,exist_ok=True);torch.manual_seed(329);torch.set_num_threads(4)
    cfg=Config(**json.loads(Path('results/dpo-final-2026-12-03/training/checkpoint-000250/config.json').read_text()))
    assert cfg.precision=='fp32' and cfg.student_steps==10
    cfg.student_guidance=7.5;cfg.activation_checkpointing=True
    start=time.monotonic();rows=[];errors=[]
    with strict_numerics(True) as numerics:
        student=StudentSampler(cfg,trainable=True);reward=PickScoreFeatures(cfg)
        params=student.parameters();initial=[p.detach().clone() for p in params]
        base_hash=frozen_hash(student);condition=student.conditioning(PROMPTS[0]);text=reward.encode_text([PROMPTS[0]])
        original_preprocess=reward.preprocess
        references={};cuda_gradient=None;cuda_delta=None;cuda_pixels=None;cuda_score=None
        save('provenance.json',dict(scope=__doc__,config=cfg.to_dict(),prompt=PROMPTS[0],seed=329,
            repeats=3,optimizer=dict(name='AdamW',lr=1e-5,weight_decay=0,clip_norm=1),
            cpu_mode='Same FP32 bicubic-AA resize on CPU with autograd through device copies; strict deterministic errors enabled',
            policy=numerics,torch=torch.__version__,gpu=torch.cuda.get_device_name()))
        def reset():
            with torch.no_grad():
                for p,o in zip(params,initial):p.copy_(o);p.grad=None
            torch.manual_seed(329)
        def score_current():
            with torch.no_grad():
                image=student.sample(student.noise(329),condition,0,checkpointing=False)
                return float(reward.score(reward.encode_images(image,checkpointing=False),text).mean())
        try:
            for mode in ['cuda_resize','cpu_resize']:
                reward.preprocess=original_preprocess if mode=='cuda_resize' else types.MethodType(cpu_preprocess,reward)
                torch.use_deterministic_algorithms(True,warn_only=mode=='cuda_resize')
                for repeat in range(3):
                    tick=time.monotonic();reset();opt=torch.optim.AdamW(params,lr=1e-5,weight_decay=0)
                    try:
                        image=student.sample(student.noise(329),condition,10,checkpointing=True)
                        pixels=reward.preprocess(image).detach().cpu()
                        value=reward.score(reward.encode_images(image,checkpointing=True),text).mean()
                        baseline=float(value.detach());(-value).backward()
                        gradients=[torch.zeros_like(p,device='cpu') if p.grad is None else p.grad.detach().cpu().clone() for p in params]
                        raw_norm=float(torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True));opt.step()
                        delta=[(p.detach()-o).cpu().clone() for p,o in zip(params,initial)]
                        del image,value
                        after=score_current()
                        if mode not in references:references[mode]=dict(gradient=gradients,delta=delta,pixels=pixels,score=baseline,candidate=after)
                        ref=references[mode]
                        row=dict(mode=mode,repeat=repeat,baseline_score=baseline,candidate_score=after,
                            actual_reward_gain=after-baseline,raw_gradient_norm=raw_norm,
                            gradient_sha256=digest(gradients),delta_sha256=digest(delta),
                            proposed_delta_l2=vector_statistics(delta)['l2'],
                            gradient_repeat=stats_compare(gradients,ref['gradient']),delta_repeat=stats_compare(delta,ref['delta']),
                            pixels_repeat_exact=torch.equal(pixels,ref['pixels']),pixels_repeat_max_abs=float((pixels-ref['pixels']).abs().max()),
                            baseline_score_difference_from_repeat0=baseline-ref['score'],candidate_score_difference_from_repeat0=after-ref['candidate'],
                            deterministic_error_mode=mode=='cpu_resize',seconds=time.monotonic()-tick)
                        if mode=='cuda_resize' and repeat==0:
                            cuda_gradient=gradients;cuda_delta=delta;cuda_pixels=pixels;cuda_score=baseline
                        if mode=='cpu_resize':
                            row.update(gradient_vs_cuda_repeat0=stats_compare(gradients,cuda_gradient),
                                delta_vs_cuda_repeat0=stats_compare(delta,cuda_delta),
                                pixels_vs_cuda_max_abs=float((pixels-cuda_pixels).abs().max()),baseline_score_vs_cuda=baseline-cuda_score)
                        rows.append(row);save('records.json',rows)
                        print(json.dumps({k:row[k] for k in ['mode','repeat','baseline_score','candidate_score','raw_gradient_norm','gradient_repeat','delta_repeat','seconds']}),flush=True)
                        del gradients,delta,pixels,opt
                    except RuntimeError as e:
                        errors.append(dict(mode=mode,repeat=repeat,error=str(e)));save('errors.json',errors)
                        print(json.dumps(dict(event='mode_failed',**errors[-1])),flush=True)
                        if mode!='cpu_resize':raise
                        break
                torch.use_deterministic_algorithms(True,warn_only=True)
            reset();assert frozen_hash(student)==base_hash
            save('complete.json',dict(seconds=time.monotonic()-start,records=len(rows),errors=errors,
                cpu_strict_repeats_completed=sum(r['mode']=='cpu_resize' for r in rows),frozen_base_unchanged=True,
                caveat='One prompt and seed. CPU/GPU interpolation can differ slightly in forward rounding; repeatability does not establish gradient conditioning or held-out quality.'))
        finally:
            reward.preprocess=original_preprocess;torch.use_deterministic_algorithms(True,warn_only=True);reset()

if __name__=='__main__':main()
