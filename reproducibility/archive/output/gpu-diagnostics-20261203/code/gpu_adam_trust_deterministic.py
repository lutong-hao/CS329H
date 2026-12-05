"""Actual Adam versus backtracked Adam on a tiny deterministic preference task.

Fresh SD1.5 LoRA, full ten-step negative-PickScore gradient. Backtracking selects
using four training images only; held-out noise and prompts are never used for
selection. Both arms get six optimizer-state updates. Adam moments advance for
the proposed gradient even when a displacement is shortened or rejected.
This is a bounded optimization diagnostic, not a quality benchmark.
"""
import gc
import json
import os
from pathlib import Path
import time
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import torch
from diffusers.utils import convert_state_dict_to_diffusers
from peft import get_peft_model_state_dict
from PIL import Image
from distillation.config import Config
from distillation.models import StudentSampler, PickScoreFeatures
from distillation.numerics import strict_numerics
from distillation.probe import vector_statistics
from gpu_fitting_control import PROMPTS, frozen_hash

OUT=Path('/opt/cs329h/results/adam-trust-deterministic')
ALPHAS=[1.,.1,.01,.001]
STEPS=6
MIN_GAIN=1e-4

def save(name,value):
    temporary=OUT/(name+'.tmp');temporary.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n');temporary.replace(OUT/name)

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    torch.manual_seed(329);torch.set_num_threads(4)
    cfg=Config(**json.loads(Path('results/dpo-final-2026-12-03/training/checkpoint-000250/config.json').read_text()))
    assert cfg.student_steps==10 and cfg.precision=='fp32'
    cfg.student_guidance=7.5;cfg.activation_checkpointing=True
    started=time.monotonic()
    with strict_numerics(True) as numerics:
        torch.use_deterministic_algorithms(True, warn_only=False)
        student=StudentSampler(cfg,trainable=True);reward=PickScoreFeatures(cfg)
        params=student.parameters();initial=[p.detach().clone() for p in params]
        base_hash=frozen_hash(student)
        prompts=[PROMPTS[i] for i in [0,1,4,5]]
        conditions=[student.conditioning(p) for p in prompts]
        texts=reward.encode_text(prompts)
        train=[dict(pid=pid,seed=seed,split='train') for pid in [0,1] for seed in [329,330]]
        held=[dict(pid=pid,seed=seed,split='seen_prompt_new_seed' if pid<2 else 'new_prompt_new_seed') for pid in range(4) for seed in [331,332]]
        save('provenance.json',dict(scope=__doc__,config=cfg.to_dict(),prompts=prompts,train=train,heldout=held,
             optimizer=dict(name='AdamW',lr=1e-5,weight_decay=0,clip_norm=1.),alphas=ALPHAS,
             minimum_training_gain=MIN_GAIN,optimizer_state_policy='Advance moments at every proposed step; only the parameter displacement is scaled or rejected.',
             numerical_policy=numerics,gpu=torch.cuda.get_device_name(),torch=torch.__version__,base_sha256=base_hash))

        def reset():
            with torch.no_grad():
                for p,v in zip(params,initial):p.copy_(v)
                for p in params:p.grad=None

        def evaluate(cases, save_prefix=None):
            rows=[]
            with torch.no_grad():
                for case in cases:
                    pid=case['pid'];noise=student.noise(case['seed'])
                    image=student.sample(noise,conditions[pid],0,checkpointing=False)
                    features=reward.encode_images(image,checkpointing=False)
                    value=float(reward.score(features,texts[pid:pid+1]).mean())
                    rows.append(dict(**case,score=value))
                    if save_prefix is not None:
                        folder=OUT/'images';folder.mkdir(exist_ok=True)
                        pixels=(image[0].detach().cpu().permute(1,2,0).numpy()*255).round().astype('uint8')
                        Image.fromarray(pixels).save(folder/f"{save_prefix}-p{pid}-s{case['seed']}.png")
            return rows

        def mean(rows):return sum(x['score'] for x in rows)/len(rows)
        def split_means(rows):
            return {label:mean([r for r in rows if r['split']==label]) for label in sorted({r['split'] for r in rows})}
        def set_fraction(before,delta,alpha):
            with torch.no_grad():
                for p,b,d in zip(params,before,delta):p.copy_(b+alpha*d)

        baseline_train=evaluate(train,'baseline');repeat_train=evaluate(train);baseline_held=evaluate(held,'baseline')
        repeat_span=max(abs(a['score']-b['score']) for a,b in zip(baseline_train,repeat_train))
        required_gain=max(MIN_GAIN,5*repeat_span)
        save('baseline.json',dict(train=baseline_train,heldout=baseline_held,repeat_train=repeat_train,
             maximum_train_repeat_difference=repeat_span,required_gain=required_gain))
        rows=[]
        try:
            for arm in ['plain_adam','backtracked_adam']:
                reset();torch.manual_seed(329)
                optimizer=torch.optim.AdamW(params,lr=1e-5,weight_decay=0)
                current_train=evaluate(train)
                assert max(abs(a['score']-b['score']) for a,b in zip(current_train,baseline_train))<1e-5,'Arm initialization mismatch'
                for step in range(1,STEPS+1):
                    tick=time.monotonic();optimizer.zero_grad(set_to_none=True)
                    before=[p.detach().clone() for p in params]
                    gradient_forward=[]
                    for case in train:
                        pid=case['pid'];noise=student.noise(case['seed'])
                        image=student.sample(noise,conditions[pid],10,checkpointing=True)
                        score=reward.score(reward.encode_images(image,checkpointing=True),texts[pid:pid+1]).mean()
                        gradient_forward.append(float(score.detach()))
                        (-score/len(train)).backward()
                        del image,score,noise
                    raw=[torch.zeros_like(p,device='cpu') if p.grad is None else p.grad.detach().cpu().clone() for p in params]
                    raw_norm=float(torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True))
                    clipped_norm=vector_statistics([torch.zeros_like(p,device='cpu') if p.grad is None else p.grad.detach().cpu() for p in params])['l2']
                    optimizer.step()
                    delta=[p.detach().clone()-b for p,b in zip(params,before)]
                    delta_norm=vector_statistics(delta)['l2']
                    predicted_score_change=-sum(float((g.double()*d.detach().cpu().double()).sum()) for g,d in zip(raw,delta))
                    baseline=mean(current_train);candidates=[];accepted_alpha=0.;accepted_train=current_train
                    for alpha in ([1.] if arm=='plain_adam' else ALPHAS):
                        set_fraction(before,delta,alpha)
                        values=evaluate(train,f'{arm}-step{step}-alpha{alpha:g}' if step==STEPS else None);gain=mean(values)-baseline
                        candidates.append(dict(alpha=alpha,train=values,training_score=mean(values),actual_gain=gain,predicted_gain=alpha*predicted_score_change))
                        if arm=='plain_adam' or gain>required_gain:
                            accepted_alpha=alpha;accepted_train=values;break
                    set_fraction(before,delta,accepted_alpha)
                    # A zero fraction restores the exact previous state. Do not
                    # use held-out values for acceptance or optimizer selection.
                    current_train=accepted_train
                    accepted_norm=vector_statistics([p.detach()-b for p,b in zip(params,before)])['l2']
                    heldout=evaluate(held,f'{arm}-step{step}-accepted' if step==STEPS else None)
                    row=dict(arm=arm,step=step,raw_gradient_norm=raw_norm,clipped_gradient_norm=clipped_norm,
                        proposed_adam_displacement_l2=delta_norm,accepted_alpha=accepted_alpha,
                        accepted_displacement_l2=accepted_norm,intended_displacement_l2=accepted_alpha*delta_norm,full_gradient_dot_proposed_score_change=predicted_score_change,
                        score_before=baseline,score_after=mean(current_train),actual_training_gain=mean(current_train)-baseline,
                        gradient_forward_mean=sum(gradient_forward)/len(gradient_forward),
                        gradient_vs_inference_forward_difference=sum(gradient_forward)/len(gradient_forward)-baseline,
                        candidates=candidates,train=current_train,heldout=heldout,heldout_means=split_means(heldout),
                        seconds=time.monotonic()-tick,peak_gpu_gb=torch.cuda.max_memory_allocated()/1e9)
                    rows.append(row);save('records.json',rows)
                    print(json.dumps({k:row[k] for k in ['arm','step','raw_gradient_norm','proposed_adam_displacement_l2','accepted_alpha','score_before','score_after','actual_training_gain','heldout_means','seconds']}),flush=True)
                    del before,delta,raw
                    gc.collect()
                assert frozen_hash(student)==base_hash,'Frozen base changed'
                folder=OUT/arm;folder.mkdir(exist_ok=True)
                adapter=get_peft_model_state_dict(student.pipe.unet)
                student.pipe.save_lora_weights(str(folder),unet_lora_layers=convert_state_dict_to_diffusers(adapter),safe_serialization=True)
                del adapter,optimizer
            save('complete.json',dict(seconds=time.monotonic()-started,steps_per_arm=STEPS,arms=2,
                frozen_base_unchanged=True,caveat='Four fixed training images, eight held-out images, one initialization. Descriptive local optimization test; no population-level quality claim.'))
        finally:reset()

if __name__=='__main__':main()
