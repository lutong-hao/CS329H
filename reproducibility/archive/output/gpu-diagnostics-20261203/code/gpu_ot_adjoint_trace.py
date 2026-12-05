"""Localize amplification of the ACTUAL initial full-batch OT gradient.

Uses the saved 100-image reference bank, all original teacher targets, frozen
pilot H/U/Hc, and the exact production prompt weighting. Selects four cases by
saved initial per-image PARAMETER-gradient norm, not score: global maximum,
maximum for piano prompt70, lower median, minimum. Each case uses one full
10-step VJP of the pooled features with the saved-batch OT feature cotangent,
plus a second negative-reward VJP on the same graph to test direction distortion.
No new training, no geometry refitting, and no source checkpoint mutation.
"""
from __future__ import annotations
import argparse
import gc
import hashlib
import json
import os
from pathlib import Path
import time
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import torch


class UniqueTrace:
    """Preserve aliases but request each differentiable tensor only once."""
    def __init__(self):self.named={}
    def record(self,name,tensor):
        if name in self.named:raise ValueError(f'Duplicate trace label {name}')
        self.named[name]=tensor
    def unique_inputs(self,excluded=()):
        excluded_ids={id(t) for t in excluded};seen={};tensors=[];aliases={}
        for name,tensor in self.named.items():
            if not tensor.requires_grad or id(tensor) in excluded_ids:continue
            key=id(tensor)
            if key not in seen:
                seen[key]=len(tensors);tensors.append(tensor)
            aliases[name]=seen[key]
        return tensors,aliases


def tensor_stats(value):
    if value is None:return None
    v=value.detach().cpu().double()
    return {'shape':list(v.shape),'l2':float(v.norm()),'rms':float(v.square().mean().sqrt()),
        'max_abs':float(v.abs().max()),'mean':float(v.mean()),'std':float(v.std(unbiased=False)),
        'finite':bool(torch.isfinite(v).all())}


def vector_alignment(left,right):
    a=left.detach().cpu().double().reshape(-1);b=right.detach().cpu().double().reshape(-1)
    na=a.norm();nb=b.norm();dot=a@b
    return {'left_norm':float(na),'right_norm':float(nb),'dot':float(dot),'cosine':float(dot/(na*nb)) if na>0 and nb>0 else None}


def select_cases(rows):
    if not rows:raise ValueError('Missing initial per-image gradient diagnostics')
    ordered=sorted(rows,key=lambda r:(r['norm'],r['prompt_id'],r['sample']))
    piano=[r for r in rows if r['prompt_id']==70]
    if not piano:raise ValueError('Requested piano prompt70 is absent')
    selected=[('global_maximum',ordered[-1]),('piano_prompt70_maximum',max(piano,key=lambda r:r['norm'])),
        ('lower_median',ordered[(len(ordered)-1)//2]),('minimum',ordered[0])]
    result={}
    for reason,row in selected:
        key=(row['prompt_id'],row['sample'],row['seed'])
        if key not in result:result[key]={'source_record':row,'selection_reasons':[]}
        result[key]['selection_reasons'].append(reason)
    return list(result.values())


def main():
    from distillation.config import Config
    from distillation.models import StudentSampler,PickScoreFeatures
    from distillation.numerics import strict_numerics,numerics_settings
    from gpu_ot_comparison import weighted_feature_cotangents,flat
    from gpu_fitting_control import frozen_hash
    ap=argparse.ArgumentParser()
    ap.add_argument('--source',type=Path,default=Path('/opt/cs329h/results/ot-comparison'))
    ap.add_argument('--output',type=Path,default=Path('/opt/cs329h/results/ot-adjoint-trace'))
    ap.add_argument('--max-seconds',type=float,default=300)
    ap.add_argument('--parameter-norm-relative-tolerance',type=float,default=1e-4)
    ap.add_argument('--feature-tolerance',type=float,default=0.)
    args=ap.parse_args();root=args.source;out=args.output;out.mkdir(parents=True,exist_ok=True)
    if (out/'complete.json').exists():raise RuntimeError('Choose fresh output directory')
    if not (root/'complete.json').exists():raise RuntimeError('Wait for primary OT experiment to complete')
    started=time.monotonic();phase='load';records=[]
    def write(name,value):
        path=out/name;tmp=path.with_name(path.name+'.tmp');tmp.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n');tmp.replace(path)
    def log(value):
        value={'elapsed_seconds':time.monotonic()-started,**value}
        with (out/'progress.jsonl').open('a') as f:f.write(json.dumps(value,allow_nan=False)+'\n')
        print(json.dumps(value,allow_nan=False),flush=True)
    provenance=json.loads((root/'provenance.json').read_text());cfg=Config(**provenance['config'])
    for path,expected in provenance['source_hashes'].items():
        if hashlib.sha256(Path(path).read_bytes()).hexdigest()!=expected:raise ValueError(f'Primary source code changed: {path}')
    if hashlib.sha256(Path('gpu_ot_comparison.py').read_bytes()).hexdigest()!=provenance['script_sha256']:
        raise ValueError('Primary OT helper script changed; verify cotangent implementation before tracing')
    source_files=['provenance.json','geometry.pt','fixed-inputs.pt','shared-step1-state.pt',
        'common-step1-adam-displacement.pt','gradients/common-step1.json','updates/common-step1.json']
    hashes={p:hashlib.sha256((root/p).read_bytes()).hexdigest() for p in source_files}
    bank=torch.load(root/'geometry.pt',weights_only=True,map_location='cpu')
    fixed=torch.load(root/'fixed-inputs.pt',weights_only=True,map_location='cpu')
    endpoint=torch.load(root/'shared-step1-state.pt',weights_only=True,map_location='cpu')['parameters']
    saved_delta=torch.load(root/'common-step1-adam-displacement.pt',weights_only=True,map_location='cpu')['delta']
    primary_gradients=json.loads((root/'gradients/common-step1.json').read_text())
    primary_update=json.loads((root/'updates/common-step1.json').read_text())
    selected=select_cases(primary_gradients['per_image'])
    prompts=provenance['teacher_manifest']['prompts'];pid_to_index={r['prompt_id']:i for i,r in enumerate(prompts)}
    torch.manual_seed(329);torch.set_num_threads(4)
    try:
      with strict_numerics(True) as policy:
        torch.use_deterministic_algorithms(True,warn_only=False)
        phase='initialize';student=StudentSampler(cfg,trainable=True);reward=PickScoreFeatures(cfg);params=student.parameters()
        initial=[p.detach().cpu().clone() for p in params]
        actual_delta=torch.cat([(after-before).reshape(-1) for before,after in zip(initial,endpoint)])
        if not torch.equal(actual_delta,saved_delta):raise ValueError('Fresh initial adapter does not exactly reproduce saved initial Adam displacement')
        initial_hashes=[hashlib.sha256(p.numpy().tobytes()).hexdigest() for p in initial]
        base_hash=frozen_hash(student)
        if base_hash!=provenance['frozen_unet_sha256']:raise ValueError('Frozen base differs from primary')
        conditions=[student.conditioning(r['prompt']) for r in prompts]
        texts=reward.encode_text([r['prompt'] for r in prompts])
        student.pipe.text_encoder.to('cpu');torch.cuda.empty_cache()
        refs=[x.cuda() for x in fixed['original_train_features']]
        targets=[x.cuda() for x in bank['teacher_features']]
        geometry={k:bank[k].cuda() for k in ['U','Hc','root']}
        cotangents=weighted_feature_cotangents(refs,refs,targets,geometry,0.,cfg.epsilon)
        if abs(cotangents['transport']-primary_update['before']['transport'])>1e-7:raise ValueError('Recomputed full-batch OT objective differs from primary')
        if cotangents['preservation']!=0:raise ValueError('Initial preservation is not zero')
        write('provenance.json',{'scope':__doc__,'source':str(root),'source_file_hashes':hashes,
            'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'config':cfg.to_dict(),
            'selected_cases':selected,'selection_basis':'Saved initial per-image parameter-VJP L2 norm, not quality. Lower median rank49/100. Duplicate selected cases are merged and reasons retained.',
            'recomputed_initial_transport':cotangents['transport'],'primary_initial_transport':primary_update['before']['transport'],
            'full_student_counts':[len(v) for v in refs],'full_teacher_counts':[len(v) for v in targets],
            'initial_adapter_exactly_reproduced':True,'torch':torch.__version__,'gpu':torch.cuda.get_device_name(),
            'policy':policy,'effective_numerics':numerics_settings(),
            'trace_caveat':'Trace makes the initial latent a differentiable leaf to expose its adjoint. Parameter VJP norm must reproduce the original untraced full-batch-cotangent replay within stated tolerance.',
            'gain_interpretation':'Adjoint norm ratios for this actual OT cotangent, not operator norms, singular values, or a proof of finite-difference correctness.',
            'reward_alignment_caveat':'Second VJP is negative mean-score cotangent -dscore/df divided by4*N_prompt, matching equal-prompt/within-prompt weights. Alignment on four gradient-selected cases is not full-batch alignment.',
            'parameter_norm_relative_tolerance':args.parameter_norm_relative_tolerance,'feature_tolerance':args.feature_tolerance})
        for case in selected:
            if time.monotonic()-started>args.max_seconds:raise TimeoutError('Adjoint trace runtime cap reached')
            row=case['source_record'];i=pid_to_index[row['prompt_id']];j=row['sample'];seed=row['seed']
            if fixed['train_seeds'][i][j]!=seed:raise ValueError('Selected diagnostic seed does not match fixed bank')
            phase=f'prompt{row["prompt_id"]}-sample{j}';tick=time.monotonic();trace=UniqueTrace()
            torch.cuda.reset_peak_memory_stats()
            image=student.sample(student.noise(seed),conditions[i],cfg.gradient_steps,checkpointing=True,trace=trace)
            feature=reward.encode_images(image,checkpointing=True,trace=trace)
            feature_error=float((feature.detach()-refs[i][j:j+1]).abs().max())
            extras,aliases=trace.unique_inputs(excluded=params)
            reward_loss_cotangent=-reward.gradients(feature,texts[i:i+1])/(len(refs)*len(refs[i]))
            raw=torch.autograd.grad(feature,params+extras,grad_outputs=cotangents['transport_grads'][i][j:j+1],allow_unused=True,retain_graph=True)
            parameter_gradient=flat(raw[:len(params)],params)
            reward_raw=torch.autograd.grad(feature,params,grad_outputs=reward_loss_cotangent,allow_unused=True)
            reward_parameter_gradient=flat(reward_raw,params)
            feature_alignment=vector_alignment(cotangents['transport_grads'][i][j:j+1],reward_loss_cotangent)
            parameter_alignment=vector_alignment(parameter_gradient,reward_parameter_gradient)
            norm=float(parameter_gradient.double().norm());expected=row['norm'];relative=abs(norm-expected)/max(expected,1e-30)
            grads=raw[len(params):];stages=[]
            for name,tensor in trace.named.items():
                gradient=grads[aliases[name]] if name in aliases else None
                stages.append({'name':name,'unique_tensor_index':aliases.get(name),'requires_grad':tensor.requires_grad,
                    'forward':tensor_stats(tensor),'adjoint':tensor_stats(gradient)})
            by_name={s['name']:s for s in stages}
            def ratio(input_name,output_name):
                a=by_name[input_name]['adjoint'];b=by_name[output_name]['adjoint']
                return a['l2']/b['l2'] if a is not None and b is not None and b['l2']>0 else None
            denoise=[{'step':k,'timestep':int(student.scheduler.timesteps[k]),
                'input_to_output_adjoint_norm_ratio':ratio(f'denoise/{k:02d}/input',f'denoise/{k:02d}/output'),
                'input_adjoint_l2':by_name[f'denoise/{k:02d}/input']['adjoint']['l2'],
                'output_adjoint_l2':by_name[f'denoise/{k:02d}/output']['adjoint']['l2']} for k in range(cfg.student_steps)]
            record={'prompt_id':row['prompt_id'],'sample':j,'seed':seed,'selection_reasons':case['selection_reasons'],
                'feature_reproduction_max_abs':feature_error,'feature_reproduction_exact':bool(torch.equal(feature.detach(),refs[i][j:j+1])),
                'parameter_vjp_norm':norm,'primary_parameter_vjp_norm':expected,'parameter_vjp_norm_relative_difference':relative,
                'ot_feature_cotangent_norm':float(cotangents['transport_grads'][i][j:j+1].double().norm()),
                'ot_vs_negative_reward_feature_cotangent':feature_alignment,
                'ot_vs_negative_reward_parameter_gradient':parameter_alignment,
                'stages':stages,'denoising_adjoint_ratios':denoise,
                'block_adjoint_ratios':{'all_denoising':ratio('denoise/00/input',f'denoise/{cfg.student_steps-1:02d}/output'),
                    'vae_and_image_scaling':ratio(f'denoise/{cfg.student_steps-1:02d}/output','image/output'),
                    'vae_decode':ratio('vae/input','vae/output'),
                    'image_preprocessing':ratio('pickscore/images','pickscore/pixels'),
                    'pickscore_encoder':ratio('pickscore/pixels','pickscore/features')},
                'seconds':time.monotonic()-tick,'peak_gpu_gb':torch.cuda.max_memory_allocated()/1e9,
                'validated':feature_error<=args.feature_tolerance and relative<=args.parameter_norm_relative_tolerance}
            records.append(record);write('records.json',records)
            torch.save({'parameter_gradient':parameter_gradient,'negative_reward_parameter_gradient':reward_parameter_gradient,'negative_reward_feature_cotangent':reward_loss_cotangent.cpu(),'actual_ot_cotangent':cotangents['transport_grads'][i][j:j+1].cpu(),
                'stage_forward_tensors':{name:t.detach().cpu() for name,t in trace.named.items()},
                'unique_stage_adjoints':[g.detach().cpu() if g is not None else None for g in grads],'aliases':aliases},out/f'case-{row["prompt_id"]}-{j}.pt')
            log({'event':'case_complete','prompt_id':row['prompt_id'],'sample':j,'parameter_vjp_norm':norm,
                'primary_parameter_vjp_norm':expected,'relative_difference':relative,'feature_error':feature_error,'validated':record['validated'],
                'block_adjoint_ratios':record['block_adjoint_ratios'],'feature_loss_cosine':feature_alignment['cosine'],'parameter_loss_cosine':parameter_alignment['cosine'],'seconds':record['seconds']})
            if not record['validated']:raise ValueError('Trace changed original feature or parameter-gradient norm beyond tolerance; inspect recorded diagnostics before interpreting amplification')
            del image,feature,raw,reward_raw,reward_parameter_gradient,reward_loss_cotangent,grads,extras,trace,parameter_gradient,stages,by_name
            gc.collect();torch.cuda.empty_cache()
        assert frozen_hash(student)==base_hash,'Frozen UNet changed'
        if [hashlib.sha256(p.detach().cpu().numpy().tobytes()).hexdigest() for p in params]!=initial_hashes:raise ValueError('Adapter changed during diagnostics')
        for path,expected in hashes.items():
            if hashlib.sha256((root/path).read_bytes()).hexdigest()!=expected:raise ValueError('Source artifact changed during trace')
        write('complete.json',{'cases':len(records),'seconds':time.monotonic()-started,'all_reproduced':all(r['validated'] for r in records),
            'frozen_base_unchanged':True,'initial_adapter_unchanged':True,'source_artifacts_unchanged':True})
    except BaseException as error:
        write('partial.json',{'phase':phase,'completed_cases':len(records),'error':f'{type(error).__name__}: {error}','seconds':time.monotonic()-started})
        raise

if __name__=='__main__':main()
