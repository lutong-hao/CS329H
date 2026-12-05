"""Bounded confirmation of base/IID-DPO at two sampling configurations.

Thirty-two content-reviewed prompts from the original experiment's held-out
pool, one fixed seed identifier per prompt, four conditions. DPO contrasts
within a configuration share exact latent noise, conditioning, scheduler and
reward preprocessing. Changing 256/10 to 512/10 varies resolution while holding the DDIM step
count fixed. Latent shape still changes, so spatial noise is not identical.
The prompt pool was used in prior diagnostics, so this is not a pristine test.
"""
import argparse
from contextlib import nullcontext
import hashlib
import json
import os
from pathlib import Path
import statistics
import time
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import torch
from PIL import Image
from distillation.config import Config
from distillation.models import StudentSampler, PickScoreFeatures
from distillation.numerics import strict_numerics, numerics_settings
from distillation.dpo_probe import stable_seed
from gpu_fitting_control import frozen_hash

OUT=Path('/opt/cs329h/results/public-confirmation')
CONDITIONS=[('base',256,10),('iid',256,10),('base',512,10),('iid',512,10)]
EXPERIMENT_SEED=20261203

def save(name,data):
    t=OUT/(name+'.tmp');t.write_text(json.dumps(data,indent=2,allow_nan=False)+'\n');t.replace(OUT/name)

def adapter_hash(student):
    h=hashlib.sha256();count=0
    for name,p in student.pipe.unet.named_parameters():
        if '.lora_' in name:
            h.update(name.encode());h.update(p.detach().cpu().numpy().tobytes());count+=p.numel()
    if count==0:raise ValueError('No loaded LoRA weights found')
    return h.hexdigest(),count

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--prompts',type=Path,default=Path('/opt/cs329h/public-confirmation-prompts.json'))
    ap.add_argument('--adapter',type=Path,default=Path('/opt/cs329h/results/dpo-stratification/iid'))
    args=ap.parse_args()
    data=json.loads(args.prompts.read_text())
    assert data.get('selection',{}).get('root_review_status')=='approved','Root content review must explicitly approve this exact prompt manifest before GPU generation'
    prompts=data['prompts']
    assert len(prompts)==32 and len({str(r['prompt_id']) for r in prompts})==32,'Expected 32 unique reviewed prompts'
    assert all(r['split']=='heldout' and isinstance(r['prompt'],str) and r['prompt'].strip() for r in prompts)
    assert len({r['prompt'] for r in prompts})==32,'Duplicate prompt texts are not distinct evaluation units'
    adapter_file=args.adapter/'pytorch_lora_weights.safetensors'
    source_adapter_hash=hashlib.sha256(adapter_file.read_bytes()).hexdigest()
    prompt_manifest_hash=hashlib.sha256(args.prompts.read_bytes()).hexdigest()
    OUT.mkdir(parents=True,exist_ok=True);(OUT/'images').mkdir(exist_ok=True)
    torch.manual_seed(329);torch.set_num_threads(4)
    cfg=Config(**json.loads(Path('results/dpo-final-2026-12-03/training/checkpoint-000250/config.json').read_text()))
    assert cfg.precision=='fp32'
    cfg.student_resolution=256;cfg.student_steps=10;cfg.student_guidance=7.5
    started=time.monotonic();rows=[];phase='initialization'
    with strict_numerics(True) as policy:
        torch.use_deterministic_algorithms(True,warn_only=False)
        student=StudentSampler(cfg,trainable=False)
        student.load_adapter(args.adapter)
        reward=PickScoreFeatures(cfg)
        # Loading a LoRA wraps base Linear modules and changes parameter names;
        # take the frozen-base hash after that wrapping, before any evaluation.
        base_hash=frozen_hash(student);loaded_adapter_hash,adapter_numel=adapter_hash(student)
        save('provenance.json',dict(scope=__doc__,config=cfg.to_dict(),prompt_manifest_path=str(args.prompts),prompt_manifest_sha256=prompt_manifest_hash,
            prompt_manifest=data,adapter_path=str(args.adapter),adapter_file_sha256=source_adapter_hash,adapter_tensor_sha256=loaded_adapter_hash,
            adapter_numel=adapter_numel,conditions=[dict(arm=a,resolution=r,ddim_steps=s) for a,r,s in CONDITIONS],guidance=7.5,
            seed_formula="stable_seed(20261203, 'public-confirmation', str(prompt_id))",
            source_models_sha256=hashlib.sha256(Path('distillation/models.py').read_bytes()).hexdigest(),
            pairing='Within each resolution/step configuration, base and IID use identical stored noise and the same conditioning/text-feature tensors.',
            resolution_caveat='Noise tensors have different shapes at different resolutions. The same seed identifier is not the same spatial noise or trajectory.',
            sampling_contrast='256/10 versus512/10 varies resolution only, with DDIM steps and guidance held fixed. Latent shape and spatial noise differ across resolutions.',
            evaluation_caveat='Content-reviewed subset of a previously used held-out pool,32 prompts,one seed each,one trained adapter. Report descriptive paired results and uncertainty; no blanket human-quality claim.',
            policy=policy,effective_numerics=numerics_settings(),torch=torch.__version__,gpu=torch.cuda.get_device_name(),frozen_base_sha256=base_hash))
        try:
            with torch.no_grad():
                for index,record in enumerate(prompts):
                    pid=record['prompt_id'];prompt=record['prompt'];seed=stable_seed(EXPERIMENT_SEED,'public-confirmation',str(pid))
                    phase=f'prompt-{index+1}'
                    # Encode once and share these exact tensors across all four conditions.
                    conditioning=student.conditioning(prompt);text=reward.encode_text([prompt])
                    noises={};noise_hashes={}
                    for resolution in [256,512]:
                        cfg.student_resolution=resolution;noises[resolution]=student.noise(seed)
                        noise_hashes[resolution]=hashlib.sha256(noises[resolution].cpu().numpy().tobytes()).hexdigest()
                    for arm,resolution,steps in CONDITIONS:
                        tick=time.monotonic();cfg.student_resolution=resolution;cfg.student_steps=steps
                        student.scheduler.set_timesteps(steps,device=student.device)
                        with student.original() if arm=='base' else nullcontext():
                            image=student.sample(noises[resolution],conditioning,0,checkpointing=False)
                        score=float(reward.score(reward.encode_images(image,checkpointing=False),text).mean())
                        image_path=f'images/{arm}-r{resolution}-n{steps}-i{index:02d}.png'
                        pixels=(image[0].cpu().permute(1,2,0).numpy()*255).round().astype('uint8')
                        Image.fromarray(pixels).save(OUT/image_path)
                        row=dict(index=index,prompt_id=pid,prompt=prompt,split='heldout',seed=seed,arm=arm,resolution=resolution,
                            ddim_steps=steps,guidance=7.5,score=score,seconds=time.monotonic()-tick,image_path=image_path,
                            latent_shape=list(noises[resolution].shape),initial_noise_sha256=noise_hashes[resolution])
                        rows.append(row);save('records.json',rows)
                    print(json.dumps(dict(event='prompt_complete',index=index,prompt_id=pid,completed_images=len(rows),
                        scores={f"{r['arm']}_{r['resolution']}_{r['ddim_steps']}":r['score'] for r in rows[-4:]},seconds=time.monotonic()-started)),flush=True)
            assert len(rows)==128
            assert frozen_hash(student)==base_hash,'Frozen base weights changed'
            assert adapter_hash(student)[0]==loaded_adapter_hash,'Loaded adapter weights changed'
            assert hashlib.sha256(adapter_file.read_bytes()).hexdigest()==source_adapter_hash,'Source adapter file changed during evaluation'
            summaries=[];effects=[]
            for arm,resolution,steps in CONDITIONS:
                rs=[r for r in rows if (r['arm'],r['resolution'],r['ddim_steps'])==(arm,resolution,steps)]
                summaries.append(dict(arm=arm,resolution=resolution,ddim_steps=steps,images=len(rs),mean_score=statistics.mean(r['score'] for r in rs),
                    median_score=statistics.median(r['score'] for r in rs),mean_seconds_per_image=statistics.mean(r['seconds'] for r in rs)))
            for resolution,steps in [(256,10),(512,10)]:
                bases={r['prompt_id']:r for r in rows if (r['arm'],r['resolution'],r['ddim_steps'])==('base',resolution,steps)}
                adapted=[r for r in rows if (r['arm'],r['resolution'],r['ddim_steps'])==('iid',resolution,steps)]
                paired=[]
                for r in adapted:
                    b=bases[r['prompt_id']];assert r['initial_noise_sha256']==b['initial_noise_sha256']
                    paired.append(dict(prompt_id=r['prompt_id'],seed=r['seed'],delta=r['score']-b['score']))
                ds=[r['delta'] for r in paired]
                effects.append(dict(resolution=resolution,ddim_steps=steps,comparison='iid_minus_base',prompts=len(ds),mean_delta=statistics.mean(ds),
                    median_delta=statistics.median(ds),mean_absolute_delta=statistics.mean(abs(d) for d in ds),win_fraction=statistics.mean(d>0 for d in ds),paired_deltas=paired))
            save('summary.json',dict(conditions=summaries,dpo_effects=effects,caveat=__doc__))
            save('complete.json',dict(images=len(rows),prompts=len(prompts),conditions=len(CONDITIONS),seconds=time.monotonic()-started,
                frozen_base_unchanged=True,adapter_unchanged=True,source_adapter_unchanged=True,strict_deterministic_errors=True))
        except BaseException as e:
            save('failure.json',dict(phase=phase,error=f'{type(e).__name__}: {e}',completed_images=len(rows)))
            raise

if __name__=='__main__':main()
