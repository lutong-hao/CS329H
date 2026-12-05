"""Bounded evaluation of the ACTUAL initial OT Adam update at smaller scales.

Run only after examining the primary OT comparison. No new gradients, no H/Hc
refit, no reward-selected steps, and no training-checkpoint mutation. All scales
use the original 100-image fixed training batch and frozen four-prompt geometry.
The initial adapter is recreated with the identical recorded seed/model setup,
then checked against saved step-one parameters, displacement, and base features.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import os
from pathlib import Path
import time
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import torch


def interpolate_parameters(initial,endpoint,scale):
    """Return exact stored endpoints at zero/one; interpolate in original dtype."""
    if not 0<=scale<=1:raise ValueError('Scale must be between zero and one')
    if scale==0:return [v.clone() for v in initial]
    if scale==1:return [v.clone() for v in endpoint]
    return [a+scale*(b-a) for a,b in zip(initial,endpoint)]


def copy_candidate_parameters(params,candidate):
    # GeomLoss can unconditionally enable grad mode inside a surrounding
    # no_grad scope. Make the leaf-parameter mutation locally safe regardless.
    with torch.no_grad():
        for parameter,value in zip(params,candidate):
            parameter.copy_(value.to(parameter.device,parameter.dtype))


def transport_for_evaluation(transport,*args):
    # Sinkhorn's envelope-gradient implementation toggles the global grad mode.
    # A local context restores the caller's mode when this evaluation returns.
    with torch.no_grad():
        return float(transport(*args).detach())


def main():
    from distillation.config import Config
    from distillation.models import StudentSampler,PickScoreFeatures
    from distillation.transport import Transport,preservation
    from distillation.numerics import strict_numerics,numerics_settings
    from gpu_fitting_control import frozen_hash
    ap=argparse.ArgumentParser()
    ap.add_argument('--source',type=Path,default=Path('/opt/cs329h/results/ot-comparison'))
    ap.add_argument('--output',type=Path,default=Path('/opt/cs329h/results/ot-step-scale'))
    ap.add_argument('--max-seconds',type=float,default=1800)
    ap.add_argument('--feature-tolerance',type=float,default=1e-4)
    args=ap.parse_args();root=args.source;out=args.output;out.mkdir(parents=True,exist_ok=True)
    if (out/'complete.json').exists():raise RuntimeError('Choose a fresh output directory')
    started=time.monotonic();phase='load_inputs';completed=[]
    def write(name,value):
        path=out/name;tmp=path.with_name(path.name+'.tmp');tmp.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n');tmp.replace(path)
    def log(row):
        row={'elapsed_seconds':time.monotonic()-started,**row}
        with (out/'progress.jsonl').open('a') as fh:fh.write(json.dumps(row,allow_nan=False)+'\n')
        print(json.dumps(row,allow_nan=False),flush=True)
    def check_time():
        if time.monotonic()-started>args.max_seconds:raise TimeoutError('Evaluation runtime cap reached')
    inputs=['provenance.json','geometry.pt','fixed-inputs.pt','shared-step1-state.pt','common-step1-adam-displacement.pt','common-step1-parameter-gradients.pt','updates/common-step1.json']
    source_hashes={name:hashlib.sha256((root/name).read_bytes()).hexdigest() for name in inputs}
    provenance=json.loads((root/'provenance.json').read_text());cfg=Config(**provenance['config'])
    if cfg.seed!=329:raise ValueError('Original harness initializes torch RNG with329; recorded config differs')
    for path,expected in provenance['source_hashes'].items():
        if hashlib.sha256(Path(path).read_bytes()).hexdigest()!=expected:raise ValueError(f'Source code drift: {path}')
    bank=torch.load(root/'geometry.pt',weights_only=True,map_location='cpu')
    fixed=torch.load(root/'fixed-inputs.pt',weights_only=True,map_location='cpu')
    endpoint=torch.load(root/'shared-step1-state.pt',weights_only=True,map_location='cpu')['parameters']
    saved_delta=torch.load(root/'common-step1-adam-displacement.pt',weights_only=True,map_location='cpu')['delta']
    gradient=torch.load(root/'common-step1-parameter-gradients.pt',weights_only=True,map_location='cpu')['vectors'][0]
    original_update=json.loads((root/'updates/common-step1.json').read_text())
    prompts=provenance['teacher_manifest']['prompts'];seeds=fixed['train_seeds']
    if [len(s) for s in seeds]!=provenance['teacher_counts']:raise ValueError('Full-count input bank changed')
    torch.manual_seed(329);torch.set_num_threads(4)
    try:
      with strict_numerics(True) as policy:
        torch.use_deterministic_algorithms(True,warn_only=False)
        phase='initialize';student=StudentSampler(cfg,trainable=True);reward=PickScoreFeatures(cfg)
        params=student.parameters();initial=[p.detach().cpu().clone() for p in params]
        if len(params)!=len(endpoint):raise ValueError('Adapter parameter count changed')
        reconstructed_delta=torch.cat([(b-a).reshape(-1) for a,b in zip(initial,endpoint)])
        if not torch.equal(saved_delta,reconstructed_delta):
            raise ValueError(f'Fresh initial adapter differs from saved Adam displacement; max error {float((saved_delta-reconstructed_delta).abs().max())}')
        base_hash=frozen_hash(student)
        if base_hash!=provenance['frozen_unet_sha256']:raise ValueError('Frozen UNet source differs')
        conditions=[student.conditioning(r['prompt']) for r in prompts];texts=reward.encode_text([r['prompt'] for r in prompts])
        student.pipe.text_encoder.to('cpu');torch.cuda.empty_cache()
        refs=[x.cuda() for x in fixed['original_train_features']]
        targets=[x.cuda() for x in bank['teacher_features']]
        geometry={k:bank[k].cuda() for k in ['U','Hc','root']};transport=Transport(cfg.epsilon)
        write('provenance.json',{'scope':__doc__,'primary_source':str(root),'source_file_hashes':source_hashes,
            'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            'scales':[0.,1e-4,.001,.01,.1,.25,.5,1.],'student_counts_each_scale':[len(s) for s in seeds],
            'geometry_scope':provenance['geometry_scope'],'teacher_manifest_sha256':provenance['teacher_manifest_sha256'],
            'initial_adapter_exactly_verified_from_saved_adam_displacement':True,
            'torch':torch.__version__,'gpu':torch.cuda.get_device_name(),'numerical_policy':policy,'effective_numerics':numerics_settings(),
            'selection_policy':'Report all scales; no candidate selected using score, no adapter published/overwritten.',
            'heldout_caveat':'Training batch step-size diagnostic only. No new held-out scores are used to select a scale.',
            'small_scale_caveat':'Exact-repeat determinism does not bound perturbation-induced FP32 rounding error through the full denoising chain. Tiny positive changes are not a numerical-accuracy guarantee.'})
        summaries=[];all_rows=[]
        with torch.no_grad():
          for scale in [0.,1e-4,.001,.01,.1,.25,.5,1.]:
            phase=f'scale-{scale:g}';tick=time.monotonic()
            candidate=interpolate_parameters(initial,endpoint,scale)
            copy_candidate_parameters(params,candidate)
            actual_delta=torch.cat([(b-a).reshape(-1) for a,b in zip(initial,candidate)])
            features=[];records=[]
            for i,seedlist in enumerate(seeds):
                fs=[]
                for j,seed in enumerate(seedlist):
                    check_time();image=student.sample(student.noise(seed),conditions[i],0,checkpointing=False)
                    feature=reward.encode_images(image,checkpointing=False).detach();fs.append(feature)
                    records.append({'scale':scale,'prompt_id':prompts[i]['prompt_id'],'prompt_index':i,'sample':j,'seed':seed,
                        'score':float(reward.score(feature,texts[i:i+1]))})
                    del image
                features.append(torch.cat(fs));log({'event':'prompt','scale':scale,'prompt_index':i,'images':len(seedlist)})
            per_prompt=[]
            for i,(f,ref,target) in enumerate(zip(features,refs,targets)):
                t=transport_for_evaluation(transport,f[None],target[None],geometry,torch.tensor([i],device=f.device))
                p=float(preservation(f[None],ref[None],geometry['U']))
                per_prompt.append({'prompt_id':prompts[i]['prompt_id'],'transport':t,'preservation':p,'score':float(reward.score(f,texts[i:i+1]).mean()),
                    'feature_displacement_norm':float((f-ref).norm()),'feature_reference_max_abs':float((f-ref).abs().max())})
            t=sum(r['transport'] for r in per_prompt)/len(per_prompt);p=sum(r['preservation'] for r in per_prompt)/len(per_prompt)
            summary={'scale':scale,'transport':t,'preservation':p,'total_for_preservation_weight':{str(lam):t+lam*p for lam in [0.,.001,.01]},
                'mean_score_equal_prompts':sum(r['score'] for r in per_prompt)/len(per_prompt),'per_prompt':per_prompt,
                'actual_displacement_norm':float(actual_delta.double().norm()),'predicted_transport_change':float(actual_delta.double()@gradient.double()),
                'seconds':time.monotonic()-tick}
            if scale==0:
                error=max(r['feature_reference_max_abs'] for r in per_prompt)
                summary['baseline_feature_reproduction_max_abs']=error
                if error>args.feature_tolerance:raise ValueError(f'Baseline feature reproduction mismatch {error}')
            if scale==1:
                summary['primary_endpoint_transport_difference']=t-original_update['after']['transport']
                summary['primary_endpoint_preservation_difference']=p-original_update['after']['preservation']
                if abs(summary['primary_endpoint_transport_difference'])>1e-4:raise ValueError('Scale1 does not reproduce primary OT endpoint')
                if abs(summary['primary_endpoint_preservation_difference'])>1e-4:raise ValueError('Scale1 does not reproduce primary preservation endpoint')
            summaries.append(summary);all_rows.extend(records);completed.append(scale)
            write('records.json',all_rows);write('summaries.json',summaries);log({'event':'scale_complete',**summary})
        for row in summaries:
            row['transport_change_vs_zero']=row['transport']-summaries[0]['transport']
            row['score_change_vs_zero']=row['mean_score_equal_prompts']-summaries[0]['mean_score_equal_prompts']
            row['objective_descent_for_weight']={str(lam):row['transport']+lam*row['preservation']<summaries[0]['transport']+lam*summaries[0]['preservation'] for lam in [0.,.001,.01]}
        write('summaries.json',summaries)
        assert frozen_hash(student)==base_hash,'Frozen UNet changed'
        for name,expected in source_hashes.items():
            if hashlib.sha256((root/name).read_bytes()).hexdigest()!=expected:raise ValueError(f'Source artifact changed during evaluation: {name}')
        write('complete.json',{'scales':completed,'images':len(all_rows),'seconds':time.monotonic()-started,'frozen_base_unchanged':True,'source_artifacts_unchanged':True})
    except BaseException as error:
        write('partial.json',{'phase':phase,'completed_scales':completed,'error':f'{type(error).__name__}: {error}','seconds':time.monotonic()-started})
        raise

if __name__=='__main__':main()
