"""Paired IID-versus-stratified timestep DPO control on a fixed tiny bank.

Both arms have identical posterior samples, pair epsilon, initialization, pair
order, optimizer, and update budget. Only timestep assignment differs. A fresh
independent permutation assigns one of eight equal timestep bins to each pair
per update; each pair retains the uniform timestep marginal. No evaluation is
used to select checkpoints. Four development prompts are a diagnostic sample,
not a population-level preference benchmark.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import statistics
import time
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import torch
from diffusers import DDPMScheduler
from diffusers.utils import convert_state_dict_to_diffusers
from peft import get_peft_model_state_dict
from PIL import Image
from distillation.config import Config
from distillation.models import StudentSampler, PickScoreFeatures
from distillation.numerics import strict_numerics, numerics_settings
from distillation.dpo import denoising_errors, diffusion_dpo_loss
from distillation.dpo_probe import fixed_inputs, stable_seed
from distillation.probe import vector_statistics
from gpu_fitting_control import PROMPTS, frozen_hash

OUT=Path('/opt/cs329h/results/dpo-stratification')
STEPS=64
PAIRS_PER_UPDATE=8
EXPERIMENT_SEED=20261203

def save(name,data):
    t=OUT/(name+'.tmp');t.write_text(json.dumps(data,indent=2,allow_nan=False)+'\n');t.replace(OUT/name)

def log(data):
    with (OUT/'progress.jsonl').open('a') as f:f.write(json.dumps(data,allow_nan=False)+'\n')
    print(json.dumps(data,allow_nan=False),flush=True)

def generator(*parts):return torch.Generator(device='cpu').manual_seed(stable_seed(EXPERIMENT_SEED,*parts))

def timestep_plan(total):
    if total%8:raise ValueError('Equal-width eight-bin control requires timestep count divisible by eight')
    width=total//8;plans={'iid':[],'stratified':[]}
    for step in range(STEPS):
        assignment=torch.randperm(8,generator=generator('timestep-bin-assignment',step)).tolist()
        uniform=[int(torch.randint(total,(1,),generator=generator('timestep-uniform',step,pair))) for pair in range(8)]
        plans['iid'].append(uniform)
        plans['stratified'].append([assignment[pair]*width+uniform[pair]%width for pair in range(8)])
    return plans

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--bank',type=Path,default=Path('/opt/cs329h/posterior-bank.pt'));args=ap.parse_args()
    OUT.mkdir(parents=True,exist_ok=True)
    torch.manual_seed(329);torch.set_num_threads(4)
    cfg=Config(**json.loads(Path('results/dpo-final-2026-12-03/training/checkpoint-000250/config.json').read_text()))
    assert cfg.precision=='fp32' and cfg.student_steps==10
    cfg.activation_checkpointing=True
    pairs=torch.load(args.bank,map_location='cpu',weights_only=True)
    assert len(pairs)==16 and [p['pid'] for p in pairs]==[i//2 for i in range(16)]
    for p in pairs:
        assert p['mean'].shape==p['std'].shape and p['mean'].shape[0]==2
        assert torch.isfinite(p['mean']).all() and torch.isfinite(p['std']).all() and (p['std']>=0).all()
        assert p['winner'] in [0,1] and p['winner']==int(p['scores'][1]>p['scores'][0])
    bank_hash=hashlib.sha256(args.bank.read_bytes()).hexdigest()
    started=time.monotonic();phase='initialization';records=[];baseline_corruption_hashes={}
    with strict_numerics(True) as policy:
        torch.use_deterministic_algorithms(True,warn_only=False)
        student=StudentSampler(cfg,trainable=True);reward=PickScoreFeatures(cfg)
        params=student.parameters();initial=[p.detach().clone() for p in params]
        base_hash=frozen_hash(student);scheduler=DDPMScheduler.from_config(student.scheduler.config)
        total=scheduler.config.num_train_timesteps;plans=timestep_plan(total);width=total//8
        conditions=[student.conditioning(p) for p in PROMPTS];texts=reward.encode_text(PROMPTS)
        save('provenance.json',dict(scope=__doc__,config=cfg.to_dict(),prompts=PROMPTS,bank_sha256=bank_hash,bank_path=str(args.bank),
            train_prompt_ids=list(range(4)),development_prompt_ids=list(range(4,8)),train_pair_indices=list(range(8)),
            pairs_per_update=8,updates_per_arm=64,beta=5000.,optimizer=dict(name='AdamW',lr=1e-5,clip_norm=1.,weight_decay=0),
            timestep_plans=plans,total_diffusion_timesteps=total,bin_width=width,
            coupling='Independent RNG streams by step/pair for posterior, epsilon, and uniform integer timestep. Same posterior and epsilon in both arms. Stratification preserves within-bin offset u modulo bin width, replacing IID bin by a fresh independent permutation of eight bins.',
            evaluation_draws_per_pair=8,evaluation_seed_formula='900000+pair_index*100+draw',
            generation_seed_formula='800000+prompt_id*100+sample; samples 0..3',
            numerical_policy=policy,effective_numerics=numerics_settings(),torch=torch.__version__,gpu=torch.cuda.get_device_name(),
            frozen_base_sha256=base_hash,caveat='Fixed tiny student-generated bank. Development data reused for descriptive diagnostics; no quality-confidence claim or hyperparameter selection.'))

        def reset():
            with torch.no_grad():
                for p,o in zip(params,initial):p.copy_(o);p.grad=None
            torch.manual_seed(329)

        def train_inputs(pair,index,step,timestep,digest):
            mean,std=pair['mean'],pair['std']
            latent=(mean+std*torch.randn(mean.shape,generator=generator('posterior',step,index),dtype=torch.float32))*student.pipe.vae.config.scaling_factor
            latent=latent[[pair['winner'],1-pair['winner']]]
            epsilon=torch.randn((1,*latent.shape[1:]),generator=generator('epsilon',step,index),dtype=torch.float32).repeat(2,1,1,1)
            digest.update(latent.contiguous().numpy().tobytes());digest.update(epsilon.contiguous().numpy().tobytes())
            latent=latent.to(student.device);epsilon=epsilon.to(student.device)
            t=torch.tensor([timestep,timestep],device=student.device)
            return scheduler.add_noise(latent,epsilon,t),epsilon,t

        def metric(pair,noisy,target,t,grad):
            cond=conditions[pair['pid']][1:].repeat(2,1,1)
            with torch.set_grad_enabled(grad):
                cur,ref=denoising_errors(student,noisy,t,cond,target,checkpointing=grad)
                loss,logit=diffusion_dpo_loss(cur,ref,5000.)
            return loss,logit

        def evaluate_noise(arm,step):
            rows=[]
            with torch.no_grad():
                for index,pair in enumerate(pairs):
                    for draw in range(8):
                        noisy,target,t=fixed_inputs(pair['mean'],pair['std'],pair['winner'],900000+index*100+draw,draw,8,scheduler,
                            device=student.device,scaling_factor=student.pipe.vae.config.scaling_factor)
                        loss,logit=metric(pair,noisy,target,t,False)
                        rows.append(dict(pid=pair['pid'],pair=index,draw=draw,timestep=int(t[0]),loss=float(loss),logit=float(logit),
                            split='train' if pair['pid']<4 else 'development'))
            save(f'{arm}-step{step}-noise-evaluation.json',rows)
            summary={}
            for split in ['train','development']:
                rs=[r for r in rows if r['split']==split];pair_logits={}
                for r in rs:pair_logits.setdefault(r['pair'],[]).append(r['logit'])
                prompt_summary=[]
                for pid in sorted({r['pid'] for r in rs}):
                    rpid=[r for r in rs if r['pid']==pid]
                    prompt_summary.append(dict(pid=pid,mean_loss=statistics.mean(r['loss'] for r in rpid),mean_logit=statistics.mean(r['logit'] for r in rpid),
                        mean_draw_accuracy=statistics.mean(float(r['logit']>0)+.5*float(r['logit']==0) for r in rpid)))
                summary[split]=dict(prompts=len(prompt_summary),pair_draws=len(rs),mean_loss=statistics.mean(r['loss'] for r in rs),
                    mean_draw_accuracy=statistics.mean(float(r['logit']>0)+.5*float(r['logit']==0) for r in rs),
                    mc_pair_accuracy=statistics.mean(float(statistics.mean(v)>0)+.5*float(statistics.mean(v)==0) for v in pair_logits.values()),
                    per_prompt=prompt_summary)
            save(f'{arm}-step{step}-noise-summary.json',summary)
            log(dict(stage='noise-evaluation',arm=arm,step=step,summary=summary))
            return rows

        def generate(arm):
            rows=[];folder=OUT/'images';folder.mkdir(exist_ok=True)
            with torch.no_grad():
                for pid in range(8):
                    for sample in range(4):
                        seed=800000+pid*100+sample
                        image=student.sample(student.noise(seed),conditions[pid],0,checkpointing=False)
                        score=float(reward.score(reward.encode_images(image,checkpointing=False),texts[pid:pid+1]).mean())
                        rows.append(dict(pid=pid,seed=seed,score=score,split='train' if pid<4 else 'development'))
                        pixels=(image[0].cpu().permute(1,2,0).numpy()*255).round().astype('uint8')
                        Image.fromarray(pixels).save(folder/f'{arm}-p{pid}-s{seed}.png')
            save(f'{arm}-generated-scores.json',rows)
            log(dict(stage='generation',arm=arm,mean_scores={split:statistics.mean(r['score'] for r in rows if r['split']==split) for split in ['train','development']}))

        try:
            phase='baseline';base_eval=evaluate_noise('base',0)
            assert all(r['logit']==0 for r in base_eval),'Initial adapter is not reference-equivalent'
            generate('base')
            for arm in ['iid','stratified']:
                reset();optimizer=torch.optim.AdamW(params,lr=1e-5,weight_decay=0)
                for step in range(STEPS):
                    phase=f'{arm}-step{step+1}';tick=time.monotonic();optimizer.zero_grad(set_to_none=True)
                    before=[p.detach().clone() for p in params];losses=[];logits=[];digest=hashlib.sha256()
                    times=plans[arm][step]
                    for index,pair in enumerate(pairs[:8]):
                        noisy,target,t=train_inputs(pair,index,step,times[index],digest)
                        loss,logit=metric(pair,noisy,target,t,True)
                        if step==0:assert logit.item()==0,'Arm initialization not reference-equivalent'
                        (loss/8).backward();losses.append(float(loss.detach()));logits.append(float(logit.detach()))
                        del noisy,target,t,loss,logit
                    corruption_hash=digest.hexdigest()
                    if arm=='iid':baseline_corruption_hashes[step]=corruption_hash
                    else:assert corruption_hash==baseline_corruption_hashes[step],'Posterior/epsilon pairing across arms failed'
                    raw_norm=float(torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True))
                    clipped=vector_statistics([p.grad.detach().cpu() for p in params if p.grad is not None])['l2']
                    optimizer.step()
                    update_norm=vector_statistics([p.detach()-b for p,b in zip(params,before)])['l2'];del before
                    bins=[t//width for t in times];counts=[bins.count(i) for i in range(8)]
                    if arm=='stratified':assert counts==[1]*8
                    row=dict(arm=arm,step=step+1,loss=statistics.mean(losses),accuracy_half_credit_ties=statistics.mean(float(v>0)+.5*float(v==0) for v in logits),
                        per_pair_losses=losses,per_pair_logits=logits,raw_gradient_norm=raw_norm,clipped_gradient_norm=clipped,actual_update_l2=update_norm,
                        timesteps=times,timestep_bins=bins,bin_counts=counts,corruption_digest=corruption_hash,seconds=time.monotonic()-tick,
                        peak_gpu_gb=torch.cuda.max_memory_allocated()/1e9)
                    records.append(row);save('records.json',records)
                    log(dict(stage='train',**row))
                assert frozen_hash(student)==base_hash,'Frozen base changed'
                folder=OUT/arm;folder.mkdir(exist_ok=True)
                adapter=get_peft_model_state_dict(student.pipe.unet)
                student.pipe.save_lora_weights(str(folder),unet_lora_layers=convert_state_dict_to_diffusers(adapter),safe_serialization=True)
                phase=f'{arm}-evaluation';evaluate_noise(arm,STEPS);generate(arm)
                del adapter,optimizer
            save('complete.json',dict(seconds=time.monotonic()-started,arms=2,updates_per_arm=STEPS,total_updates=len(records),
                frozen_base_unchanged=True,paired_corruption_digest_checks=64,strict_deterministic_errors=True,
                caveat='Four training and four development prompts, one initialization. Timestep-stratification comparison is descriptive; no statistical quality-improvement claim.'))
        except BaseException as e:
            save('failure.json',dict(phase=phase,error=f'{type(e).__name__}: {e}',completed_updates=len(records)))
            raise
        finally:reset()

if __name__=='__main__':main()
