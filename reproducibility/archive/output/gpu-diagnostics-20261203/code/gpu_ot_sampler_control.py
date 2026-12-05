"""Independent stock-pipeline equivalence, then OT sampling-quality controls.

Requires the primary OT experiment to have completed. First compares the custom
StudentSampler to diffusers StableDiffusionPipeline using exactly the same base,
DDIM scheduler, CFG, prompt embeddings and initial noise, with per-step latent
and final float-image comparisons. Only this stock call temporarily disables its
safety checker, restoring the object afterward. No training or source mutation.

If equivalence passes, evaluates the base at256/10,512/10,256/30, followed optionally
by each final OT adapter at512/10. Four original training prompts and four held-out
noise seeds per prompt: these are same-prompt noise controls, not unseen prompts.
Within512/10, adapter/base contrasts use identical noise; across resolutions the
same seed identifier produces a different latent shape and trajectory.
"""
from __future__ import annotations
import argparse
from contextlib import nullcontext
import hashlib
import inspect
import json
import os
from pathlib import Path
import statistics
import time
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import torch


def tensor_hash(value):return hashlib.sha256(value.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


def difference(left,right):
    if left.shape!=right.shape:raise ValueError(f'Tensor shapes differ: {left.shape}, {right.shape}')
    d=left.detach().float().cpu()-right.detach().float().cpu()
    return {'exact':bool(torch.equal(left.detach().cpu(),right.detach().cpu())),
        'max_abs':float(d.abs().max()),'mean_abs':float(d.abs().mean()),'rmse':float(d.square().mean().sqrt())}


class LatentTrace:
    def __init__(self):self.outputs={}
    def record(self,name,tensor):
        if name.startswith('denoise/') and name.endswith('/output'):
            self.outputs[int(name.split('/')[1])]=tensor.detach().cpu().clone()


def main():
    from PIL import Image
    import diffusers
    from distillation.config import Config
    from distillation.models import StudentSampler,PickScoreFeatures
    from distillation.numerics import strict_numerics,numerics_settings
    from gpu_fitting_control import frozen_hash
    ap=argparse.ArgumentParser()
    ap.add_argument('--source',type=Path,default=Path('/opt/cs329h/results/ot-comparison'))
    ap.add_argument('--output',type=Path,default=Path('/opt/cs329h/results/ot-sampler-control'))
    ap.add_argument('--skip-adapters',action='store_true')
    ap.add_argument('--max-seconds',type=float,default=900)
    ap.add_argument('--equivalence-tolerance',type=float,default=1e-5)
    args=ap.parse_args();root=args.source;out=args.output;out.mkdir(parents=True,exist_ok=True)
    if (out/'complete.json').exists():raise RuntimeError('Choose a fresh output directory')
    if not (root/'complete.json').is_file():raise RuntimeError('Primary OT experiment must complete before this optional control')
    complete=json.loads((root/'complete.json').read_text());steps=complete['steps_per_arm']
    provenance=json.loads((root/'provenance.json').read_text());cfg=Config(**provenance['config'])
    fixed=torch.load(root/'fixed-inputs.pt',weights_only=True,map_location='cpu')
    prompt_rows=provenance['teacher_manifest']['prompts']
    seeds=[values[:4] for values in fixed['heldout_seeds']]
    if len(seeds)!=4 or any(len(s)!=4 for s in seeds):raise ValueError('Require four prompts and four existing held-out noises each')
    for path,expected in provenance['source_hashes'].items():
        if hashlib.sha256(Path(path).read_bytes()).hexdigest()!=expected:raise ValueError(f'Primary source code drift: {path}')
    files=['complete.json','provenance.json','fixed-inputs.pt','evaluations/base-heldout-noise.json']
    if not args.skip_adapters:
        files += [f'adapters/lambda{lam:g}-step{steps}/training-state.pt' for lam in [0.,.001,.01]]
    source_hashes={p:hashlib.sha256((root/p).read_bytes()).hexdigest() for p in files}
    started=time.monotonic();phase='initialization';records=[];equivalence=[]
    def write(name,value):
        path=out/name;path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_name(path.name+'.tmp')
        tmp.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n');tmp.replace(path)
    def log(row):
        row={'elapsed_seconds':time.monotonic()-started,**row}
        with (out/'progress.jsonl').open('a') as f:f.write(json.dumps(row,allow_nan=False)+'\n')
        print(json.dumps(row,allow_nan=False),flush=True)
    def check_time():
        if time.monotonic()-started>args.max_seconds:raise TimeoutError('Optional forward-only control runtime cap reached')
    def save_image(image,label):
        path=out/'images'/f'{label}.png';path.parent.mkdir(parents=True,exist_ok=True)
        Image.fromarray((image[0].detach().cpu().permute(1,2,0).numpy()*255).round().astype('uint8')).save(path)
        return str(path.relative_to(out))
    torch.manual_seed(329);torch.set_num_threads(4)
    try:
      with strict_numerics(True) as policy:
        torch.use_deterministic_algorithms(True,warn_only=False)
        student=StudentSampler(cfg,trainable=True);reward=PickScoreFeatures(cfg);params=student.parameters()
        base_hash=frozen_hash(student)
        if base_hash!=provenance['frozen_unet_sha256']:raise ValueError('Frozen UNet differs from primary run')
        conditions=[student.conditioning(row['prompt']) for row in prompt_rows]
        texts=reward.encode_text([row['prompt'] for row in prompt_rows])
        # Keep all pipeline modules on CUDA during the independent stock call:
        # pipeline device inference may inspect its frozen text encoder.
        original_scheduler=student.scheduler
        if student.pipe.scheduler is not original_scheduler:raise ValueError('Custom and pipeline schedulers are not shared')
        stock_source=inspect.getsource(type(student.pipe).__call__)
        (out/'stock-pipeline-call-source.txt').write_text(stock_source)
        write('provenance.json',{'scope':__doc__,'primary_source':str(root),'primary_completed_steps':steps,
            'source_file_hashes':source_hashes,'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            'stock_pipeline_class':type(student.pipe).__name__,'stock_pipeline_source_sha256':hashlib.sha256(stock_source.encode()).hexdigest(),
            'diffusers':diffusers.__version__,'torch':torch.__version__,'gpu':torch.cuda.get_device_name(),
            'config':cfg.to_dict(),'frozen_unet_sha256':base_hash,'numerical_policy':policy,'effective_numerics':numerics_settings(),
            'prompt_ids':[r['prompt_id'] for r in prompt_rows],'heldout_seeds':seeds,
            'equivalence_cases':'First two safe original training prompts, first two existing held-out seeds each.',
            'equivalence_tolerance':args.equivalence_tolerance,
            'base_sampling_conditions':[[256,10],[512,10],[256,30]],
            'adapter_condition':None if args.skip_adapters else [512,10],
            'resolution_pairing_caveat':'Same seed but different latent shape across resolutions. Adapter/base comparisons within512/10 use exact same noise tensors.',
            'evaluation_scope':'Four training prompts with held-out noise; no unseen-prompt generalization claim.'})
        phase='stock_equivalence';cfg.student_resolution=256;cfg.student_steps=10;cfg.student_guidance=7.5
        with torch.no_grad(),student.original():
          for i in range(2):
            for sample,seed in enumerate(seeds[i][:2]):
                check_time();noise=student.noise(seed);trace=LatentTrace()
                student.scheduler.set_timesteps(10,device=student.device)
                custom=student.sample(noise.clone(),conditions[i],0,checkpointing=False,trace=trace)
                custom_timesteps=student.scheduler.timesteps.detach().cpu().clone()
                stock_latents={}
                def callback(pipeline,index,timestep,callback_kwargs):
                    stock_latents[index]=callback_kwargs['latents'].detach().cpu().clone()
                    return callback_kwargs
                safety_checker=student.pipe.safety_checker
                try:
                    student.pipe.safety_checker=None
                    stock=student.pipe(prompt=None,prompt_embeds=conditions[i][1:].clone(),negative_prompt_embeds=conditions[i][:1].clone(),
                        latents=noise.clone(),num_inference_steps=10,guidance_scale=7.5,guidance_rescale=0.,eta=0.,height=256,width=256,
                        output_type='pt',callback_on_step_end=callback,callback_on_step_end_tensor_inputs=['latents']).images
                finally:
                    student.pipe.safety_checker=safety_checker
                if not torch.equal(custom_timesteps,student.scheduler.timesteps.cpu()):raise ValueError('Stock/custom timestep schedules differ')
                if set(trace.outputs)!=set(stock_latents) or len(stock_latents)!=10:raise ValueError('Missing denoising trajectory points')
                trajectory=[{'step':k,'timestep':int(custom_timesteps[k]),**difference(trace.outputs[k],stock_latents[k])} for k in sorted(stock_latents)]
                imdiff=difference(custom,stock)
                passes=imdiff['max_abs']<=args.equivalence_tolerance and max(r['max_abs'] for r in trajectory)<=args.equivalence_tolerance
                row={'prompt_id':prompt_rows[i]['prompt_id'],'prompt_index':i,'sample':sample,'seed':seed,'initial_noise_sha256':tensor_hash(noise),
                    'image_difference':imdiff,'latent_trajectory_differences':trajectory,'passed':passes,
                    'custom_score':float(reward.score(reward.encode_images(custom,checkpointing=False),texts[i:i+1])),
                    'stock_score':float(reward.score(reward.encode_images(stock,checkpointing=False),texts[i:i+1])),
                    'custom_image':save_image(custom,f'custom-p{i}-s{sample}'),'stock_image':save_image(stock,f'stock-p{i}-s{sample}')}
                torch.save({'custom':trace.outputs,'stock':stock_latents},out/f'latent-trajectories-p{i}-s{sample}.pt')
                equivalence.append(row);write('equivalence.json',equivalence);log({'event':'equivalence',**row})
        if not all(r['passed'] for r in equivalence):
            write('complete.json',{'stock_equivalence_passed':False,'quality_sweep_skipped':True,'reason':'Custom sampler did not match the independent stock pipeline within tolerance.',
                'seconds':time.monotonic()-started,'equivalence_cases':len(equivalence),'frozen_base_unchanged':frozen_hash(student)==base_hash})
            return
        phase='base_quality'
        student.pipe.text_encoder.to('cpu');torch.cuda.empty_cache()
        noise_bank={}
        for resolution in [256,512]:
            cfg.student_resolution=resolution
            noise_bank[resolution]=[[student.noise(seed).cpu() for seed in seedlist] for seedlist in seeds]
        historical=json.loads((root/'evaluations/base-heldout-noise.json').read_text())['records']
        historical_scores={(r['prompt_id'],r['seed']):r['score'] for r in historical}
        def evaluate(arm,resolution,steps_count):
            cfg.student_resolution=resolution;cfg.student_steps=steps_count;student.scheduler.set_timesteps(steps_count,device=student.device)
            with torch.no_grad(),student.original() if arm=='base' else nullcontext():
              for i,seedlist in enumerate(seeds):
                for sample,seed in enumerate(seedlist):
                    check_time();tick=time.monotonic();noise=noise_bank[resolution][i][sample].to(student.device)
                    image=student.sample(noise.clone(),conditions[i],0,checkpointing=False)
                    score=float(reward.score(reward.encode_images(image,checkpointing=False),texts[i:i+1]))
                    row={'arm':arm,'resolution':resolution,'ddim_steps':steps_count,'guidance':7.5,'prompt_id':prompt_rows[i]['prompt_id'],
                        'prompt_index':i,'sample':sample,'seed':seed,'initial_noise_sha256':tensor_hash(noise),'latent_shape':list(noise.shape),
                        'score':score,'seconds':time.monotonic()-tick,'image_path':save_image(image,f'{arm}-r{resolution}-n{steps_count}-p{i}-s{sample}')}
                    if (arm,resolution,steps_count)==('base',256,10):
                        row['primary_score_difference']=score-historical_scores[(row['prompt_id'],seed)]
                        if abs(row['primary_score_difference'])>1e-4:raise ValueError('Base256/10 does not reproduce primary evaluation')
                    records.append(row);write('records.json',records)
                log({'event':'quality_prompt','arm':arm,'resolution':resolution,'steps':steps_count,'prompt_index':i,'completed_images':len(records)})
        for resolution,steps_count in [(256,10),(512,10),(256,30)]:evaluate('base',resolution,steps_count)
        if not args.skip_adapters:
          for lam in [0.,.001,.01]:
            phase=f'lambda{lam:g}-51210'
            path=root/f'adapters/lambda{lam:g}-step{steps}/training-state.pt'
            state=torch.load(path,weights_only=True,map_location='cpu')['parameters']
            if len(state)!=len(params) or any(a.shape!=b.shape for a,b in zip(params,state)):raise ValueError('Adapter parameter structure differs')
            with torch.no_grad():
                for p,value in zip(params,state):p.copy_(value.to(p.device,p.dtype))
            expected=[tensor_hash(v) for v in state]
            evaluate(f'lambda{lam:g}',512,10)
            if [tensor_hash(p) for p in params]!=expected:raise ValueError('Adapter changed during inference')
        assert frozen_hash(student)==base_hash,'Frozen UNet changed'
        for path,expected in source_hashes.items():
            if hashlib.sha256((root/path).read_bytes()).hexdigest()!=expected:raise ValueError(f'Primary artifact changed: {path}')
        groups=sorted(set((r['arm'],r['resolution'],r['ddim_steps']) for r in records))
        summaries=[];paired=[]
        for arm,resolution,steps_count in groups:
            rows=[r for r in records if (r['arm'],r['resolution'],r['ddim_steps'])==(arm,resolution,steps_count)]
            summaries.append({'arm':arm,'resolution':resolution,'ddim_steps':steps_count,'images':len(rows),
                'mean_score_equal_prompts':statistics.mean(statistics.mean(r['score'] for r in rows if r['prompt_index']==i) for i in range(4)),
                'mean_seconds_per_image':statistics.mean(r['seconds'] for r in rows)})
            if arm!='base':
                base={(r['prompt_id'],r['seed']):r for r in records if(r['arm'],r['resolution'],r['ddim_steps'])==('base',resolution,steps_count)}
                for r in rows:
                    b=base[(r['prompt_id'],r['seed'])];assert r['initial_noise_sha256']==b['initial_noise_sha256']
                    paired.append({'arm':arm,'resolution':resolution,'ddim_steps':steps_count,'prompt_id':r['prompt_id'],'seed':r['seed'],'score_delta':r['score']-b['score']})
        write('summary.json',{'conditions':summaries,'paired_adapter_deltas':paired,'scope':__doc__})
        write('complete.json',{'stock_equivalence_passed':True,'equivalence_cases':len(equivalence),'quality_images':len(records),
            'seconds':time.monotonic()-started,'frozen_base_unchanged':True,'source_artifacts_unchanged':True,'adapters_unchanged_during_inference':not args.skip_adapters})
    except BaseException as error:
        write('partial.json',{'phase':phase,'equivalence_cases':len(equivalence),'quality_images':len(records),'error':f'{type(error).__name__}: {error}','seconds':time.monotonic()-started})
        raise

if __name__=='__main__':main()
