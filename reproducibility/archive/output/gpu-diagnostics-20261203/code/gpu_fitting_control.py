"""Real SD1.5 control on newly generated, PickScore-labeled student images.

This is a fitting/transfer diagnostic, not a reproduction of the missing
SDXL-bank checkpoints. All arms start at the same rank-8 zero-output adapter.
"""
import copy
import hashlib
import json
import os
from pathlib import Path
import time

os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import torch
from diffusers import DDPMScheduler
from diffusers.utils import convert_state_dict_to_diffusers
from peft import get_peft_model_state_dict, set_peft_model_state_dict
from PIL import Image
from distillation.config import Config
from distillation.models import StudentSampler, PickScoreFeatures
from distillation.numerics import strict_numerics
from distillation.dpo import denoising_errors, diffusion_dpo_loss
from distillation.dpo_probe import fixed_inputs

OUT = Path('/opt/cs329h/results')
PROMPTS = [
    'A photograph of a red panda resting on a mossy tree branch',
    'A watercolor painting of a lighthouse beside a stormy sea',
    'A photograph of a ceramic teapot beside a bowl of oranges',
    'An oil painting of a mountain village in the evening light',
    'A photograph of an otter floating in a quiet river',
    'A watercolor painting of a windmill in a field of flowers',
    'A photograph of a glass vase beside a bowl of apples',
    'An oil painting of a coastal village in the morning light',
]

def write(name, data):
    target = OUT / name
    tmp = target.with_suffix(target.suffix + '.tmp')
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + '\n')
    tmp.replace(target)

def log(data):
    with (OUT / 'progress.jsonl').open('a') as f:
        f.write(json.dumps(data, allow_nan=False) + '\n')
    print(json.dumps(data), flush=True)

def frozen_hash(student):
    h = hashlib.sha256()
    for name, p in student.pipe.unet.named_parameters():
        if '.lora_' not in name:
            h.update(name.encode()); h.update(p.detach().cpu().numpy().tobytes())
    return h.hexdigest()

def main():
    OUT.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    torch.manual_seed(329)
    config_file = Path('results/dpo-final-2026-12-03/training/checkpoint-000250/config.json')
    cfg = Config(**json.loads(config_file.read_text()))
    started = time.monotonic()
    with strict_numerics(True) as policy:
        student = StudentSampler(cfg, trainable=True)
        reward = PickScoreFeatures(cfg)
        noise_scheduler = DDPMScheduler.from_config(student.scheduler.config)
        initial = {k: v.detach().cpu().clone() for k, v in get_peft_model_state_dict(student.pipe.unet).items()}
        base_hash = frozen_hash(student)
        conditions = [student.conditioning(p) for p in PROMPTS]
        texts = reward.encode_text(PROMPTS)
        pairs = []
        with torch.no_grad(), student.original():
            for pid, prompt in enumerate(PROMPTS):
                images, scores = [], []
                for sample in range(4):
                    seed = 10000 + pid * 100 + sample
                    image = student.sample(student.noise(seed), conditions[pid])
                    score = float(reward.score(reward.encode_images(image), texts[pid:pid+1]).item())
                    images.append(image.cpu()); scores.append(score)
                    Image.fromarray((image[0].permute(1,2,0).cpu().numpy()*255).round().astype('uint8')).save(OUT / f'bank-{pid}-{sample}.png')
                for a, b in ((0,1),(2,3)):
                    posterior = student.pipe.vae.encode(torch.cat([images[a], images[b]]).cuda()*2-1).latent_dist
                    pairs.append(dict(pid=pid, mean=posterior.mean.cpu(), std=posterior.std.cpu(), winner=int(scores[b]>scores[a]), scores=[scores[a],scores[b]]))
                log(dict(stage='bank', pid=pid, prompt=prompt, scores=scores, seconds=time.monotonic()-started))
        torch.save(pairs, OUT/'posterior-bank.pt')
        write('provenance.json', dict(scope=__doc__, config=cfg.to_dict(), prompts=PROMPTS,
            train_prompt_ids=list(range(4)), development_prompt_ids=list(range(4,8)),
            torch=torch.__version__, gpu=torch.cuda.get_device_name(), numerical_policy=policy,
            base_unet_sha256=base_hash, source_commit='80b2f3a5ceda3650edf5d48f9d81fd6f994d1916'))

        def inputs(pair, seed, stratum=0, draws=1):
            return fixed_inputs(pair['mean'],pair['std'],pair['winner'],seed,stratum,draws,
                noise_scheduler,device='cuda',scaling_factor=student.pipe.vae.config.scaling_factor)

        def metric(pair, seed, stratum=0, draws=1, grad=False):
            noisy, target, t = inputs(pair,seed,stratum,draws)
            cond = conditions[pair['pid']][1:].repeat(2,1,1)
            with torch.set_grad_enabled(grad):
                cur, ref = denoising_errors(student,noisy,t,cond,target,checkpointing=grad)
                loss, logits = diffusion_dpo_loss(cur,ref,5000.)
            return loss, logits, ref

        def evaluate(arm, step):
            records=[]
            with torch.no_grad():
                for index,pair in enumerate(pairs):
                    for draw in range(8):
                        loss,logit,_ = metric(pair,900000+index*100+draw,draw,8)
                        records.append(dict(pid=pair['pid'],pair=index,draw=draw,loss=float(loss),logit=float(logit)))
            write(f'{arm}-step{step}-noise-evaluation.json',records)
            log(dict(stage='noise-evaluation',arm=arm,step=step,mean_loss=sum(r['loss'] for r in records)/len(records)))

        def generate(arm):
            records=[]
            with torch.no_grad():
                for pid in range(8):
                    for sample in range(4):
                        seed=800000+pid*100+sample
                        image=student.sample(student.noise(seed),conditions[pid])
                        score=float(reward.score(reward.encode_images(image),texts[pid:pid+1]))
                        records.append(dict(pid=pid,seed=seed,score=score))
                        Image.fromarray((image[0].permute(1,2,0).cpu().numpy()*255).round().astype('uint8')).save(OUT/f'{arm}-{pid}-{sample}.png')
            write(f'{arm}-generated-scores.json',records)
            log(dict(stage='generation',arm=arm,mean_score=sum(r['score'] for r in records)/len(records)))

        # At zero-output initialization beta scales the same local gradient.
        # Measure the raw norm AND the actual clipped Adam displacement.
        beta_control=[];beta_deltas={};beta_reference=None
        for beta in [500.,5000.,50000.]:
            set_peft_model_state_dict(student.pipe.unet,initial)
            params=student.parameters()
            before=[p.detach().clone() for p in params]
            opt=torch.optim.AdamW(params,lr=1e-5,weight_decay=0)
            opt.zero_grad(set_to_none=True)
            noisy,target,t=inputs(pairs[0],55555)
            cur,ref=denoising_errors(student,noisy,t,conditions[0][1:].repeat(2,1,1),target,checkpointing=True)
            if beta_reference is None:beta_reference=ref.detach().clone()
            assert torch.equal(ref,beta_reference)
            loss,logit=diffusion_dpo_loss(cur,ref,beta)
            assert logit.item()==0
            loss.backward()
            raw_norm=torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
            opt.step()
            delta=torch.cat([(p.detach()-old).flatten().cpu() for p,old in zip(params,before)])
            beta_deltas[beta]=delta
            beta_control.append(dict(beta=beta,initial_loss=float(loss.detach()),
                raw_gradient_norm=float(raw_norm),adam_displacement_l2=float(delta.double().norm())))
            del opt,before,cur,ref,loss,logit,noisy,target,t,delta
        reference_delta=beta_deltas[5000.].double()
        for row in beta_control:
            delta=beta_deltas[row['beta']].double()
            row['relative_displacement_difference_vs_beta5000']=float((delta-reference_delta).norm()/reference_delta.norm())
        write('beta-gradient-scale-control.json',dict(scope='Identical pair, corruption, zero-output adapter and fresh Adam state; not a claim that beta has no effect after learning.',records=beta_control))
        set_peft_model_state_dict(student.pipe.unet,initial)
        evaluate('base',0)
        generate('base')
        for arm, fresh, lr in [('fixed',False,1e-5),('fresh',True,1e-5),('fresh-lr1e-4',True,1e-4)]:
            set_peft_model_state_dict(student.pipe.unet,initial)
            torch.manual_seed(329)
            params=student.parameters()
            optimizer=torch.optim.AdamW(params,lr=lr,weight_decay=0)
            reference_start=[]
            for i,pair in enumerate(pairs[:8]):
                with torch.no_grad():
                    loss,logit,ref=metric(pair,50000+i)
                assert logit.item()==0, 'Adapter initialization is not reference-equivalent'
                reference_start.append(ref.cpu())
            for step in range(64):
                tick=time.monotonic(); optimizer.zero_grad(set_to_none=True)
                losses=[]; logits=[]
                for i,pair in enumerate(pairs[:8]):
                    seed=50000+i+(step*1000 if fresh else 0)
                    loss,logit,ref=metric(pair,seed,grad=True)
                    if not fresh:
                        assert torch.equal(ref.cpu(),reference_start[i]), 'Frozen reference drifted'
                    (loss/8).backward(); losses.append(float(loss.detach())); logits.append(float(logit.detach()))
                norm=torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
                optimizer.step()
                log(dict(stage='train',arm=arm,step=step+1,loss=sum(losses)/8,accuracy=sum(x>0 for x in logits)/8,
                    gradient_norm=float(norm),seconds=time.monotonic()-tick,peak_gpu_gb=torch.cuda.max_memory_allocated()/1e9))
            assert frozen_hash(student)==base_hash, 'Frozen base parameters changed'
            adapter=get_peft_model_state_dict(student.pipe.unet)
            dest=OUT/arm;dest.mkdir()
            student.pipe.save_lora_weights(str(dest),unet_lora_layers=convert_state_dict_to_diffusers(adapter),safe_serialization=True)
            evaluate(arm,64);generate(arm)
            del optimizer
        # Exercise the actual exported adapter loading path on the final arm.
        with torch.no_grad():
            before=student.sample(student.noise(888),conditions[0]).cpu()
        student.pipe.unload_lora_weights()
        student.load_adapter(OUT/'fresh-lr1e-4')
        with torch.no_grad():
            after=student.sample(student.noise(888),conditions[0]).cpu()
        write('roundtrip.json',dict(exact=torch.equal(before,after),max_abs=float((before-after).abs().max())))
        assert torch.equal(before,after), 'Exported adapter changed generated pixels'
        write('complete.json',dict(seconds=time.monotonic()-started,scope=__doc__,frozen_base_unchanged=True))

if __name__=='__main__':
    main()
