"""Resume ONLY the interrupted lambda0.01 third OT update from its saved step2.

Preserves the primary code/provenance and all completed arm artifacts. Restores
LoRA parameters AND every Adam moment/counter, revalidates the exact fixed100
input/target bank and step2 T/P/per-image scores, then executes one full-count
10-step VJP update with the original algorithm. No new geometry or seed choices.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import time
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import torch


def validate_adam_step(params,optimizer,expected_step):
    grouped=[p for group in optimizer.param_groups for p in group['params']]
    if [id(p) for p in grouped]!=[id(p) for p in params]:raise ValueError('Adam parameter grouping/order differs')
    if {id(p) for p in optimizer.state}!={id(p) for p in params}:raise ValueError('Adam state must cover every parameter exactly')
    for p in params:
        state=optimizer.state[p]
        if 'step' not in state or float(state['step'])!=expected_step:raise ValueError('Unexpected Adam step counter')
        for key in ['exp_avg','exp_avg_sq']:
            if key not in state or state[key].shape!=p.shape or state[key].dtype!=p.dtype:raise ValueError(f'Invalid Adam {key} shape/dtype')
            if not torch.isfinite(state[key]).all():raise ValueError(f'Non-finite Adam {key}')
    return {'parameters_with_state':len(params),'step':expected_step}


def restore_validated(params,optimizer,saved,expected_step):
    from gpu_ot_comparison import restore
    if len(params)!=len(saved['parameters']):raise ValueError('Checkpoint parameter count differs')
    for p,value in zip(params,saved['parameters']):
        if p.shape!=value.shape or p.dtype!=value.dtype:raise ValueError('Checkpoint parameter shape/dtype differs')
        if not torch.isfinite(value).all():raise ValueError('Non-finite checkpoint parameter')
    saved_ids=[pid for group in saved['optimizer']['param_groups'] for pid in group['params']]
    if len(saved_ids)!=len(params) or len(set(saved_ids))!=len(params) or set(saved['optimizer']['state'])!=set(saved_ids):
        raise ValueError('Saved Adam state does not cover every parameter exactly')
    restore(params,optimizer,saved)
    return validate_adam_step(params,optimizer,expected_step)


def main():
    from PIL import Image
    from diffusers.utils import convert_state_dict_to_diffusers
    from peft import get_peft_model_state_dict
    from distillation.config import Config
    from distillation.models import StudentSampler,PickScoreFeatures
    from distillation.numerics import strict_numerics,numerics_settings
    from gpu_ot_comparison import snapshot,weighted_feature_cotangents,assign_flat,flat,vector_stats
    from gpu_fitting_control import frozen_hash
    ap=argparse.ArgumentParser()
    ap.add_argument('--source',type=Path,default=Path('/opt/cs329h/results/ot-comparison'))
    ap.add_argument('--max-seconds',type=float,default=2400)
    ap.add_argument('--validation-tolerance',type=float,default=1e-4)
    ap.add_argument('--replay-tolerance',type=float,default=1e-4)
    args=ap.parse_args();root=args.source;label='lambda0.01-step3';lam=.01
    if (root/'complete.json').exists():raise RuntimeError('Primary already has a completion marker; do not resume twice')
    if (root/f'updates/{label}.json').exists():raise RuntimeError('Interrupted update already has metrics; inspect it before retrying')
    required_labels=['common-step1','lambda0-step2','lambda0.001-step2','lambda0.01-step2','lambda0-step3','lambda0.001-step3']
    required=['provenance.json','geometry.pt','fixed-inputs.pt','adapters/lambda0.01-step2/training-state.pt',
        'evaluations/lambda0.01-step2-training.json']+[f'updates/{v}.json' for v in required_labels]
    for v in required_labels:
        required += [f'adapters/{v}/pytorch_lora_weights.safetensors',f'adapters/{v}/training-state.pt']
    hashes={p:hashlib.sha256((root/p).read_bytes()).hexdigest() for p in sorted(set(required))}
    provenance=json.loads((root/'provenance.json').read_text());cfg=Config(**provenance['config'])
    original_script_hash=hashlib.sha256(Path('gpu_ot_comparison.py').read_bytes()).hexdigest()
    if original_script_hash!=provenance['script_sha256']:raise ValueError('Original primary script hash changed')
    for path,expected in provenance['source_hashes'].items():
        if hashlib.sha256(Path(path).read_bytes()).hexdigest()!=expected:raise ValueError(f'Original model/objective code changed: {path}')
    if str(torch.__version__)!=provenance['torch']:raise ValueError('PyTorch version differs from original run')
    if cfg.gradient_steps!=10 or cfg.student_steps!=10 or cfg.precision!='fp32':raise ValueError('Unexpected original sampler configuration')
    fixed=torch.load(root/'fixed-inputs.pt',weights_only=True,map_location='cpu')
    bank=torch.load(root/'geometry.pt',weights_only=True,map_location='cpu')
    saved=torch.load(root/'adapters/lambda0.01-step2/training-state.pt',weights_only=True,map_location='cpu')
    old_update=json.loads((root/'updates/lambda0.01-step2.json').read_text())
    old_eval=json.loads((root/'evaluations/lambda0.01-step2-training.json').read_text())
    old_scores={(r['prompt_id'],r['sample'],r['seed']):r['score'] for r in old_eval['records']}
    prompts=provenance['teacher_manifest']['prompts'];train_seeds=fixed['train_seeds'];held_seeds=fixed['heldout_seeds']
    if len(prompts)!=4 or [len(s) for s in train_seeds]!=provenance['teacher_counts']:raise ValueError('Full original training counts changed')
    if len(old_scores)!=sum(map(len,train_seeds)):raise ValueError('Incomplete saved step2 score bank')
    started=time.monotonic();phase='initialize';resume_events=[]
    def write(name,data):
        target=root/name;target.parent.mkdir(parents=True,exist_ok=True);tmp=target.with_name(target.name+'.tmp')
        tmp.write_text(json.dumps(data,indent=2,allow_nan=False)+'\n');tmp.replace(target)
    def log(row):
        row={'resumed':True,'elapsed_seconds':time.monotonic()-started,**row};resume_events.append(row)
        with (root/'resume-progress.jsonl').open('a') as f:f.write(json.dumps(row,allow_nan=False)+'\n')
        print(json.dumps(row,allow_nan=False),flush=True)
    def check_time():
        if time.monotonic()-started>args.max_seconds:raise TimeoutError('Resume runtime cap reached')
    torch.manual_seed(329);torch.set_num_threads(4)
    try:
      with strict_numerics(True) as policy:
        torch.use_deterministic_algorithms(True,warn_only=False)
        student=StudentSampler(cfg,trainable=True);reward=PickScoreFeatures(cfg);params=student.parameters()
        optimizer=torch.optim.AdamW(params,lr=cfg.learning_rate,weight_decay=0)
        restored=restore_validated(params,optimizer,saved,2)
        if any(group['lr']!=1e-5 or group['weight_decay']!=0 for group in optimizer.param_groups):raise ValueError('Restored optimizer differs from original settings')
        base_hash=frozen_hash(student)
        if base_hash!=provenance['frozen_unet_sha256']:raise ValueError('Frozen base changed across restart')
        conditions=[student.conditioning(r['prompt']) for r in prompts];texts=reward.encode_text([r['prompt'] for r in prompts])
        student.pipe.text_encoder.to('cpu');torch.cuda.empty_cache()
        refs=[f.cuda() for f in fixed['original_train_features']];targets=[f.cuda() for f in bank['teacher_features']]
        geometry={k:bank[k].cuda() for k in ['U','Hc','root']}
        resume_provenance={'scope':__doc__,'resumed_label':label,'restored_from':'adapters/lambda0.01-step2/training-state.pt',
            'protected_source_hashes':hashes,'original_script_sha256':original_script_hash,
            'resume_script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'torch':torch.__version__,
            'gpu':torch.cuda.get_device_name(),'policy':policy,'effective_numerics':numerics_settings(),'optimizer_restoration':restored,
            'config':cfg.to_dict(),'teacher_counts':provenance['teacher_counts'],'geometry_scope':provenance['geometry_scope'],
            'restart_validation':'Full saved step2 features were not persisted. Reproduce T/P and every saved per-image score, plus prompt means, before replaying the step; this is not an exact cross-restart feature check.',
            'validation_tolerance':args.validation_tolerance,'within_resume_replay_tolerance':args.replay_tolerance}
        write('resume-provenance.json',resume_provenance)
        def collect(seed_lists,name,save_images):
            tick=time.monotonic();features=[];records=[]
            with torch.no_grad():
              for i,seedlist in enumerate(seed_lists):
                fs=[]
                for j,seed in enumerate(seedlist):
                    check_time();im=student.sample(student.noise(seed),conditions[i],0,checkpointing=False)
                    f=reward.encode_images(im,checkpointing=False).detach();fs.append(f)
                    row={'prompt_id':prompts[i]['prompt_id'],'prompt_index':i,'sample':j,'seed':seed,'score':float(reward.score(f,texts[i:i+1]))}
                    if save_images:
                        path=root/'images'/name/f'{i}-{j}.png';path.parent.mkdir(parents=True,exist_ok=True)
                        Image.fromarray((im[0].detach().cpu().permute(1,2,0).numpy()*255).round().astype('uint8')).save(path)
                        row['image_path']=str(path.relative_to(root))
                    records.append(row);del im
                features.append(torch.cat(fs));log({'event':'collect_prompt','label':name,'prompt_index':i,'images':len(seedlist)})
            means=[sum(r['score'] for r in records if r['prompt_index']==i)/len(seed_lists[i]) for i in range(4)]
            write(f'evaluations/{name}.json',{'label':name,'records':records,'per_prompt_mean':means,'mean_score_equal_prompts':sum(means)/4,'seconds':time.monotonic()-tick})
            return features,records,means
        phase='validate_checkpoint';features,validation_rows,before_scores=collect(train_seeds,'resume-step2-validation',False)
        c=weighted_feature_cotangents(features,refs,targets,geometry,lam,cfg.epsilon)
        score_errors=[abs(r['score']-old_scores[(r['prompt_id'],r['sample'],r['seed'])]) for r in validation_rows]
        validation={'transport_abs_error':abs(c['transport']-old_update['after']['transport']),
            'preservation_abs_error':abs(c['preservation']-old_update['after']['preservation']),
            'total_abs_error':abs(c['total']-old_update['after']['total']),
            'per_image_score_max_abs_error':max(score_errors),
            'per_prompt_score_max_abs_error':max(abs(a-b) for a,b in zip(before_scores,old_update['after_prompt_scores'])),
            'per_prompt_transport_max_abs_error':max(abs(a['transport']-b['transport']) for a,b in zip(c['per_prompt'],old_update['after']['per_prompt'])),
            'per_prompt_preservation_max_abs_error':max(abs(a['preservation']-b['preservation']) for a,b in zip(c['per_prompt'],old_update['after']['per_prompt']))}
        validation['passed']=all(v<=args.validation_tolerance for v in validation.values())
        resume_provenance['checkpoint_validation']=validation;write('resume-provenance.json',resume_provenance);log({'event':'checkpoint_validated',**validation})
        if not validation['passed']:raise ValueError('Restart failed to reproduce saved step2 objective/scores; no update executed')
        phase='full_vjp';tick=time.monotonic();dimension=sum(p.numel() for p in params)
        total=torch.zeros(dimension);prompt_vectors=[];rows=[];per_prompt=[];maximum_replay_error=0
        torch.cuda.reset_peak_memory_stats()
        for i,seedlist in enumerate(train_seeds):
            subtotal=torch.zeros(dimension)
            for j,seed in enumerate(seedlist):
                check_time();im=student.sample(student.noise(seed),conditions[i],cfg.gradient_steps,checkpointing=True)
                f=reward.encode_images(im,checkpointing=True)
                error=float((f.detach()-features[i][j:j+1]).abs().max());maximum_replay_error=max(maximum_replay_error,error)
                if error>args.replay_tolerance:raise ValueError('Within-resume replay features changed')
                raw=torch.autograd.grad(f,params,grad_outputs=c['total_grads'][i][j:j+1],allow_unused=True)
                vector=flat(raw,params)
                if not torch.isfinite(vector).all():raise FloatingPointError('Non-finite resumed VJP')
                subtotal.add_(vector)
                rows.append({'prompt_id':prompts[i]['prompt_id'],'sample':j,'seed':seed,'feature_replay_max_abs':error,**vector_stats(vector)})
                if (j+1)%4==0 or j+1==len(seedlist):log({'event':'replay_progress','label':label,'prompt_index':i,'completed_prompt_images':j+1,'prompt_images':len(seedlist),'seconds':time.monotonic()-tick,'peak_gpu_gb':torch.cuda.max_memory_allocated()/1e9})
                del im,f,raw,vector
            total.add_(subtotal);prompt_vectors.append([subtotal]);sample_rows=[r for r in rows if r['prompt_id']==prompts[i]['prompt_id']]
            norms=[r['norm'] for r in sample_rows];squares=sorted([n*n for n in norms],reverse=True)
            per_prompt.append({'prompt_id':prompts[i]['prompt_id'],**vector_stats(subtotal),
                'coherence':float(subtotal.double().norm())/sum(norms) if sum(norms)>0 else None,
                'largest_image_norm_fraction':max(norms)/sum(norms) if sum(norms)>0 else None,
                'top5_image_gradient_energy_fraction':sum(squares[:5])/sum(squares) if sum(squares)>0 else None})
        norm_sum=sum(r['norm'] for r in rows);sq=sorted([r['norm']**2 for r in rows],reverse=True)
        grad_report={'label':label,'components':False,'gradient_meaning':'Transport + lambda*preservation','per_image':rows,'per_prompt':per_prompt,
            'global':vector_stats(total),'seconds':time.monotonic()-tick,'max_feature_replay_error':maximum_replay_error,
            'peak_gpu_gb':torch.cuda.max_memory_allocated()/1e9,'coherence':float(total.double().norm())/norm_sum if norm_sum else None,
            'coherence_definition':'Norm of summed per-image VJPs / sum of their norms; small means cancellation.',
            'top5_image_gradient_energy_fraction':sum(sq[:5])/sum(sq) if sum(sq)>0 else None,
            'prompt_gradient_cosines':[[vector_stats(a[0],b[0])['cosine'] for b in prompt_vectors] for a in prompt_vectors],'resumed':True}
        write(f'gradients/{label}.json',grad_report);torch.save({'components':False,'vectors':[total],'per_prompt_vectors':prompt_vectors},root/f'{label}-parameter-gradients.pt')
        phase='adam_update';before_flat=torch.cat([p.detach().reshape(-1).cpu() for p in params]);validate_adam_step(params,optimizer,2)
        optimizer.zero_grad(set_to_none=True);assign_flat(params,total);raw_norm=torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True);optimizer.step()
        validate_adam_step(params,optimizer,3)
        after_flat=torch.cat([p.detach().reshape(-1).cpu() for p in params]);delta=after_flat-before_flat
        torch.save({'delta':delta,'parameter_shapes':[list(p.shape) for p in params]},root/f'{label}-adam-displacement.pt')
        # Persist the finished update immediately, before lengthy evaluations.
        dest=root/'adapters'/label;dest.mkdir(parents=True,exist_ok=True)
        student.pipe.save_lora_weights(str(dest),unet_lora_layers=convert_state_dict_to_diffusers(get_peft_model_state_dict(student.pipe.unet)),safe_serialization=True)
        torch.save(snapshot(params,optimizer),dest/'training-state.pt')
        phase='after_evaluation';after_features,_,after_scores=collect(train_seeds,label+'-training',True)
        after=weighted_feature_cotangents(after_features,refs,targets,geometry,lam,cfg.epsilon)
        collect(held_seeds,label+'-heldout-noise',True)
        update={'event':'update','label':label,'step':3,'preservation_weight':lam,'raw_gradient_norm':float(raw_norm),'clipped_gradient_norm':min(float(raw_norm),1.),
            'actual_parameter_update':vector_stats(delta,total),'predicted_total_loss_change':float(delta.double()@total.double()),
            'descent_update_cosine':-vector_stats(delta,total)['cosine'] if delta.norm()>0 and total.norm()>0 else None,
            'before':{k:c[k] for k in ['transport','preservation','total','per_prompt']},
            'after':{k:after[k] for k in ['transport','preservation','total','per_prompt']},
            'before_prompt_scores':before_scores,'after_prompt_scores':after_scores,'resumed':True}
        write(f'updates/{label}.json',update);log(update)
        assert frozen_hash(student)==base_hash,'Frozen base changed during resumed update'
        for path,expected in hashes.items():
            if hashlib.sha256((root/path).read_bytes()).hexdigest()!=expected:raise ValueError(f'Protected source artifact changed: {path}')
        original_elapsed=0
        if (root/'progress.jsonl').exists():
            for line in (root/'progress.jsonl').read_text().splitlines():
                try:original_elapsed=max(original_elapsed,json.loads(line).get('elapsed_seconds',0))
                except json.JSONDecodeError:pass
        result={'scope':provenance['scope'],'completed_labels':required_labels+[label],'steps_per_arm':3,'preservation_weights':[0.,.001,.01],
            'teacher_counts':provenance['teacher_counts'],'student_counts_each_update':provenance['teacher_counts'],
            'seconds':original_elapsed+time.monotonic()-started,'resume_seconds':time.monotonic()-started,
            'frozen_base_unchanged':True,'strict_deterministic_errors':True,'geometry_scope':provenance['geometry_scope'],
            'resumed_after_spot_preemption':True,'resume_provenance':'resume-provenance.json','all_original_artifacts_unchanged':True}
        write('complete.json',result);write('resume-complete.json',result)
    except BaseException as error:
        write('resume-partial.json',{'phase':phase,'error':f'{type(error).__name__}: {error}','seconds':time.monotonic()-started,'complete':False})
        raise

if __name__=='__main__':main()
