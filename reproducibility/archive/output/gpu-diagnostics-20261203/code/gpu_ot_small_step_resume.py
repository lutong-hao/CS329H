"""Finish interrupted small-step OT updates2/3 from the exact saved step1 state.

Restore LoRA parameters and all Adam moments/counters at lr1e-8, then regenerate
all100 fixed images and require BITWISE equality against saved step1 features.
Also check T/P/total and each original per-image score before any update.
Keep all original completed artifacts/provenance untouched. Full10 gradients,
lambda=.01, original frozen geometry/teacher bank and seeds; no new selections.
This remains a secondary control, not the primary original-lr OT experiment.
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


def restore_small_step_optimizer(params,optimizer,saved,expected_step=1):
    """Restore complete saved Adam state and reject an altered optimizer policy."""
    from gpu_ot_resume import restore_validated
    expected={'lr':1e-8,'weight_decay':0,'betas':(.9,.999),'eps':1e-8,
              'amsgrad':False,'maximize':False,'capturable':False,'differentiable':False}
    for group in saved['optimizer']['param_groups']:
        for key,value in expected.items():
            actual=group.get(key)
            if key=='betas' and actual is not None:actual=tuple(actual)
            if actual!=value:raise ValueError(f'Saved Adam {key} differs from small-step policy')
        if group.get('fused') is not None or group.get('foreach') is not None:
            raise ValueError('Saved Adam fused/foreach implementation differs')
    result=restore_validated(params,optimizer,saved,expected_step)
    if any(not torch.equal(p.detach().cpu(),value) for p,value in zip(params,saved['parameters'])):
        raise ValueError('Restored parameters differ from saved values')
    return {**result,'learning_rate':1e-8,'exact_parameter_copy':True}


def require_exact_saved_features(features,saved_features):
    """Avoid silently changing this numerically sensitive objective on restart."""
    if len(features)!=len(saved_features):raise ValueError('Saved feature prompt count differs')
    maxima=[]
    for current,saved in zip(features,saved_features):
        if current.shape!=saved.shape or current.dtype!=saved.dtype:
            raise ValueError('Saved feature shape/dtype differs')
        current=current.detach().cpu();saved=saved.detach().cpu()
        if not torch.isfinite(current).all() or not torch.isfinite(saved).all():raise ValueError('Non-finite restart features')
        error=float((current-saved).abs().max());maxima.append(error)
        if not torch.equal(current,saved):
            raise ValueError(f'Restart feature drift before any update: maxabs={error}; exact equality required')
    return {'saved_feature_max_abs_error':max(maxima),'saved_features_bitwise_equal':True,
            'per_prompt_feature_max_abs':maxima}


def main():
    from PIL import Image
    from diffusers.utils import convert_state_dict_to_diffusers
    from peft import get_peft_model_state_dict
    from distillation.config import Config
    from distillation.models import StudentSampler,PickScoreFeatures
    from distillation.numerics import strict_numerics,numerics_settings
    from gpu_ot_comparison import snapshot,weighted_feature_cotangents,flat,vector_stats
    from gpu_ot_resume import validate_adam_step
    from gpu_ot_small_step_control import apply_adam_update
    from gpu_fitting_control import frozen_hash
    ap=argparse.ArgumentParser()
    ap.add_argument('--source',type=Path,default=Path('/opt/cs329h/results/ot-small-step-control'))
    ap.add_argument('--primary-source',type=Path,default=Path('/opt/cs329h/results/ot-comparison'))
    ap.add_argument('--max-seconds',type=float,default=2400)
    ap.add_argument('--validation-tolerance',type=float,default=1e-4)
    ap.add_argument('--replay-tolerance',type=float,default=1e-4)
    args=ap.parse_args();out=args.source;root=args.primary_source
    first_label='full10-lr1e-8-lambda0.01-step1'
    if (out/'complete.json').exists() or (out/'resume-progress.jsonl').exists():
        raise RuntimeError('Already complete or already resumed; inspect existing artifacts before another resume')
    for step in [2,3]:
        label=f'full10-lr1e-8-lambda0.01-step{step}'
        if (out/f'updates/{label}.json').exists() or (out/f'adapters/{label}/training-state.pt').exists():
            raise RuntimeError('A remaining update already has a saved checkpoint; do not repeat it')
    provenance=json.loads((out/'provenance.json').read_text())
    primary=json.loads((root/'provenance.json').read_text())
    cfg=Config(**provenance['config'])
    if (cfg.gradient_steps,cfg.student_steps,cfg.precision,cfg.learning_rate,cfg.max_grad_norm,cfg.preservation_weight,cfg.seed)!=(10,10,'fp32',1e-8,1.,.01,329):
        raise ValueError('Small-step sampler or optimizer configuration changed')
    cfg.output=str(out)
    original_small_hash=hashlib.sha256(Path('gpu_ot_small_step_control.py').read_bytes()).hexdigest()
    if original_small_hash!=provenance['script_sha256']:raise ValueError('Original small-step script changed')
    original_primary_hash=hashlib.sha256(Path('gpu_ot_comparison.py').read_bytes()).hexdigest()
    if original_primary_hash!=primary['script_sha256'] or original_primary_hash!=provenance['source_script_sha256']:
        raise ValueError('Original primary objective/replay helper changed')
    resume_helper_hash=hashlib.sha256(Path('gpu_ot_resume.py').read_bytes()).hexdigest()
    if resume_helper_hash!='b270bd0c625724cb256c6d4680b25e21465a3475887585100b8ae1bdc8406d0a':
        raise ValueError('Audited optimizer restoration helper changed')
    for path,expected in primary['source_hashes'].items():
        if hashlib.sha256(Path(path).read_bytes()).hexdigest()!=expected:raise ValueError(f'Original model/objective source changed: {path}')
    if str(torch.__version__)!=primary['torch'] or str(torch.__version__)!=provenance['torch']:
        raise ValueError('PyTorch version differs across restart')
    source_hashes=provenance['source_file_hashes']
    for name,expected in source_hashes.items():
        if hashlib.sha256((root/name).read_bytes()).hexdigest()!=expected:raise ValueError(f'Protected primary input changed: {name}')
    # Protect every existing result, including the interrupted partial gradient
    # input tensors. Resumed before-features use a separate subdirectory.
    protected={str(p.relative_to(out)):hashlib.sha256(p.read_bytes()).hexdigest()
               for p in sorted(out.rglob('*')) if p.is_file()}
    fixed=torch.load(root/'fixed-inputs.pt',weights_only=True,map_location='cpu')
    bank=torch.load(root/'geometry.pt',weights_only=True,map_location='cpu')
    saved=torch.load(out/f'adapters/{first_label}/training-state.pt',weights_only=True,map_location='cpu')
    saved_features=torch.load(out/f'{first_label}-after-features.pt',weights_only=True,map_location='cpu')['features']
    previous_update=json.loads((out/f'updates/{first_label}.json').read_text())
    previous_evaluation=json.loads((out/f'evaluations/{first_label}-training.json').read_text())
    previous_scores={(r['prompt_id'],r['sample'],r['seed']):r['score'] for r in previous_evaluation['records']}
    prompts=primary['teacher_manifest']['prompts'];train_seeds=fixed['train_seeds'];held_seeds=fixed['heldout_seeds']
    if len(prompts)!=4 or [len(s) for s in train_seeds]!=primary['teacher_counts'] or primary['teacher_counts']!=provenance['teacher_counts']:
        raise ValueError('Original full training counts changed')
    expected_identities={(p['prompt_id'],j,seed) for p,seeds in zip(prompts,train_seeds) for j,seed in enumerate(seeds)}
    if len(previous_evaluation['records'])!=100 or set(previous_scores)!=expected_identities:
        raise ValueError('Saved step1 score bank does not cover the full original100 identities')
    started=time.monotonic();phase='initialize';completed=[first_label]
    def write(name,value):
        if name in protected:raise RuntimeError(f'Refusing to replace protected existing artifact: {name}')
        target=out/name;target.parent.mkdir(parents=True,exist_ok=True);tmp=target.with_name(target.name+'.tmp')
        tmp.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n');tmp.replace(target)
    def log(row):
        row={'resumed':True,'elapsed_seconds':time.monotonic()-started,**row}
        with (out/'resume-progress.jsonl').open('a') as f:f.write(json.dumps(row,allow_nan=False)+'\n')
        print(json.dumps(row,allow_nan=False),flush=True)
    def check_time():
        if time.monotonic()-started>args.max_seconds:raise TimeoutError('Small-step OT resume runtime cap reached')
    torch.manual_seed(329);torch.set_num_threads(4)
    try:
      with strict_numerics(True) as policy:
        torch.use_deterministic_algorithms(True,warn_only=False)
        student=StudentSampler(cfg,trainable=True);reward=PickScoreFeatures(cfg);params=student.parameters()
        optimizer=torch.optim.AdamW(params,lr=cfg.learning_rate,weight_decay=0)
        restored=restore_small_step_optimizer(params,optimizer,saved,1)
        base_hash=frozen_hash(student)
        if base_hash!=primary['frozen_unet_sha256'] or base_hash!=provenance['frozen_unet_sha256']:
            raise ValueError('Frozen base changed across restart')
        conditions=[student.conditioning(r['prompt']) for r in prompts];texts=reward.encode_text([r['prompt'] for r in prompts])
        student.pipe.text_encoder.to('cpu');torch.cuda.empty_cache()
        refs=[f.cuda() for f in fixed['original_train_features']];targets=[f.cuda() for f in bank['teacher_features']]
        geometry={k:bank[k].cuda() for k in ['U','Hc','root']}
        resume_provenance={'scope':__doc__,'experiment_label':'OT small-step full-gradient control','resumed_steps':[2,3],
            'restored_from':f'adapters/{first_label}/training-state.pt','original_small_step_script_sha256':original_small_hash,
            'original_primary_script_sha256':original_primary_hash,'optimizer_restore_helper_sha256':resume_helper_hash,
            'resume_script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            'protected_existing_artifact_hashes':protected,'protected_primary_input_hashes':source_hashes,
            'torch':torch.__version__,'gpu':torch.cuda.get_device_name(),'config':cfg.to_dict(),
            'optimizer_restoration':restored,'numerical_policy':policy,'effective_numerics':numerics_settings(),
            'full_forward_steps':10,'differentiated_steps':10,'learning_rate':1e-8,'preservation_weight':.01,
            'teacher_counts':primary['teacher_counts'],'student_counts_each_update':primary['teacher_counts'],
            'geometry_scope':primary['geometry_scope'],'geometry_refitted':False,'frozen_unet_sha256':base_hash,
            'train_seeds':train_seeds,'heldout_seeds':held_seeds,
            'restart_validation':'Bitwise equality for all100 saved full-feature vectors required before updating. Independently compare T/P/total and every per-image score.',
            'feature_validation_tolerance':0.,'objective_score_validation_tolerance':args.validation_tolerance,
            'within_resume_replay_tolerance':args.replay_tolerance,
            'selection':'Continue the predeclared three updates at lr1e-8; no new selection or held-out tuning.'}
        write('resume-provenance.json',resume_provenance)
        def scores(fs):return [float(reward.score(f,texts[i:i+1]).mean()) for i,f in enumerate(fs)]
        def collect(seed_lists,label):
            tick=time.monotonic();fs_all=[];rows=[]
            with torch.no_grad():
              for i,seedlist in enumerate(seed_lists):
                fs=[]
                for j,seed in enumerate(seedlist):
                    check_time();im=student.sample(student.noise(seed),conditions[i],0,checkpointing=False)
                    f=reward.encode_images(im,checkpointing=False).detach();fs.append(f)
                    path=out/'images'/label/f'{i}-{j}.png';path.parent.mkdir(parents=True,exist_ok=True)
                    Image.fromarray((im[0].detach().cpu().permute(1,2,0).numpy()*255).round().astype('uint8')).save(path)
                    rows.append({'prompt_id':prompts[i]['prompt_id'],'prompt_index':i,'sample':j,'seed':seed,
                        'score':float(reward.score(f,texts[i:i+1])),'image_path':str(path.relative_to(out))});del im
                fs_all.append(torch.cat(fs));log({'event':'collect_prompt','label':label,'prompt_index':i,'images':len(seedlist)})
            means=[sum(r['score'] for r in rows if r['prompt_index']==i)/len(seed_lists[i]) for i in range(4)]
            write(f'evaluations/{label}.json',{'label':label,'records':rows,'per_prompt_mean':means,'mean_score_equal_prompts':sum(means)/4,'seconds':time.monotonic()-tick})
            return fs_all
        phase='checkpoint-validation'
        features=collect(train_seeds,'resume-step1-validation')
        validation=require_exact_saved_features(features,saved_features)
        current_evaluation=json.loads((out/'evaluations/resume-step1-validation.json').read_text())
        current_scores={(r['prompt_id'],r['sample'],r['seed']):r['score'] for r in current_evaluation['records']}
        if set(current_scores)!=expected_identities:raise ValueError('Regenerated input identities differ')
        c=weighted_feature_cotangents(features,refs,targets,geometry,.01,cfg.epsilon)
        before_scores=scores(features)
        errors={'transport_abs_error':abs(c['transport']-previous_update['after']['transport']),
            'preservation_abs_error':abs(c['preservation']-previous_update['after']['preservation']),
            'total_abs_error':abs(c['total']-previous_update['after']['total']),
            'per_image_score_max_abs_error':max(abs(current_scores[k]-previous_scores[k]) for k in expected_identities),
            'per_prompt_score_max_abs_error':max(abs(a-b) for a,b in zip(before_scores,previous_update['after_prompt_scores'])),
            'per_prompt_transport_max_abs_error':max(abs(a['transport']-b['transport']) for a,b in zip(c['per_prompt'],previous_update['after']['per_prompt'])),
            'per_prompt_preservation_max_abs_error':max(abs(a['preservation']-b['preservation']) for a,b in zip(c['per_prompt'],previous_update['after']['per_prompt']))}
        validation.update(errors);validation['passed']=all(v<=args.validation_tolerance for v in errors.values())
        resume_provenance['checkpoint_validation']=validation;write('resume-provenance.json',resume_provenance)
        write('resume-checkpoint-validation.json',validation);log({'event':'checkpoint_validated',**validation})
        if not validation['passed']:raise ValueError('Saved small-step1 objective/scores did not reproduce; no update executed')
        torch.save({'features':[f.cpu() for f in features]},out/'resume-validated-step1-features.pt')
        for step in range(2,4):
            label=f'full10-lr1e-8-lambda0.01-step{step}';phase=label+'-vjp';tick=time.monotonic()
            c=weighted_feature_cotangents(features,refs,targets,geometry,.01,cfg.epsilon)
            before_scores=scores(features)
            (out/'resume-artifacts').mkdir(exist_ok=True)
            torch.save({'features':[f.cpu() for f in features],'transport_cotangents':[g.cpu() for g in c['transport_grads']],
                'preservation_cotangents':[g.cpu() for g in c['preservation_grads']],'total_cotangents':[g.cpu() for g in c['total_grads']]},out/f'resume-artifacts/{label}-before-features.pt')
            total=torch.zeros(sum(p.numel() for p in params));prompt_vectors=[];rows=[];per_prompt=[];max_error=0
            torch.cuda.reset_peak_memory_stats()
            for i,seedlist in enumerate(train_seeds):
                subtotal=torch.zeros_like(total)
                for j,seed in enumerate(seedlist):
                    check_time();im=student.sample(student.noise(seed),conditions[i],10,checkpointing=True)
                    f=reward.encode_images(im,checkpointing=True)
                    error=float((f.detach()-features[i][j:j+1]).abs().max());max_error=max(max_error,error)
                    if error>args.replay_tolerance:raise ValueError('Full10 forward differs between graph-free generation and full-gradient replay')
                    raw=torch.autograd.grad(f,params,grad_outputs=c['total_grads'][i][j:j+1],allow_unused=True)
                    vector=flat(raw,params)
                    if not torch.isfinite(vector).all():raise FloatingPointError('Non-finite full-gradient VJP')
                    subtotal.add_(vector)
                    rows.append({'prompt_id':prompts[i]['prompt_id'],'sample':j,'seed':seed,'feature_replay_max_abs':error,**vector_stats(vector)})
                    if (j+1)%4==0 or j+1==len(seedlist):log({'event':'replay_progress','label':label,'prompt_index':i,'completed_prompt_images':j+1,'prompt_images':len(seedlist),'seconds':time.monotonic()-tick,'peak_gpu_gb':torch.cuda.max_memory_allocated()/1e9})
                    del im,f,raw,vector
                total.add_(subtotal);prompt_vectors.append([subtotal]);pr=[r for r in rows if r['prompt_id']==prompts[i]['prompt_id']]
                norms=[r['norm'] for r in pr];squares=sorted([n*n for n in norms],reverse=True)
                per_prompt.append({'prompt_id':prompts[i]['prompt_id'],**vector_stats(subtotal),
                    'coherence':float(subtotal.double().norm())/sum(norms) if sum(norms)>0 else None,
                    'largest_image_norm_fraction':max(norms)/sum(norms) if sum(norms)>0 else None,
                    'top5_image_gradient_energy_fraction':sum(squares[:5])/sum(squares) if sum(squares)>0 else None})
            norm_sum=sum(r['norm'] for r in rows);energy=sorted([r['norm']**2 for r in rows],reverse=True)
            grad={'label':label,'components':False,'gradient_meaning':'Full10-step gradient of transport + .01*preservation',
                'full_forward_steps':10,'differentiated_steps':10,'per_image':rows,'per_prompt':per_prompt,'global':vector_stats(total),
                'seconds':time.monotonic()-tick,'max_feature_replay_error':max_error,'peak_gpu_gb':torch.cuda.max_memory_allocated()/1e9,
                'coherence':float(total.double().norm())/norm_sum if norm_sum else None,
                'top5_image_gradient_energy_fraction':sum(energy[:5])/sum(energy) if sum(energy)>0 else None,
                'prompt_gradient_cosines':[[vector_stats(a[0],b[0])['cosine'] for b in prompt_vectors] for a in prompt_vectors]}
            write(f'gradients/{label}.json',grad);torch.save({'components':False,'vectors':[total],'per_prompt_vectors':prompt_vectors},out/f'{label}-parameter-gradients.pt')
            phase=label+'-update';validate_adam_step(params,optimizer,step-1)
            delta,norm=apply_adam_update(params,optimizer,total,1.)
            validate_adam_step(params,optimizer,step)
            if len(optimizer.state)!=len(params) or any(float(optimizer.state[p]['step'])!=step for p in params):raise ValueError('Unexpected Adam update count')
            torch.save({'delta':delta,'parameter_shapes':[list(p.shape) for p in params]},out/f'{label}-adam-displacement.pt')
            displacement_comparison=None
            dest=out/'adapters'/label;dest.mkdir(parents=True,exist_ok=True)
            student.pipe.save_lora_weights(str(dest),unet_lora_layers=convert_state_dict_to_diffusers(get_peft_model_state_dict(student.pipe.unet)),safe_serialization=True)
            torch.save(snapshot(params,optimizer),dest/'training-state.pt')
            write(f'updates/{label}-pending-evaluation.json',{'label':label,'step':step,'checkpoint_saved':True,'full_forward_steps':10,'differentiated_steps':10})
            phase=label+'-evaluation';after_features=collect(train_seeds,label+'-training')
            # Persist newly generated full-batch features before held-out evaluation.
            torch.save({'features':[f.cpu() for f in after_features]},out/f'{label}-after-features.pt')
            after=weighted_feature_cotangents(after_features,refs,targets,geometry,.01,cfg.epsilon)
            collect(held_seeds,label+'-heldout-noise')
            predicted=float(delta.double()@total.double())
            update={'event':'update','label':label,'step':step,'preservation_weight':.01,'full_forward_steps':10,'differentiated_steps':10,
                'raw_gradient_norm':float(norm),'clipped_gradient_norm':min(float(norm),1.),'actual_parameter_update':vector_stats(delta,total),
                'full_gradient_dot_actual_delta':predicted,'predicted_total_loss_change':predicted,'learning_rate':cfg.learning_rate,
                'prediction_caveat':'Full-objective first-order prediction; actual finite changes also include curvature and FP32 effects.',
                'descent_update_cosine':-vector_stats(delta,total)['cosine'] if delta.norm()>0 and total.norm()>0 else None,
                'before':{k:c[k] for k in ['transport','preservation','total','per_prompt']},
                'after':{k:after[k] for k in ['transport','preservation','total','per_prompt']},
                'before_prompt_scores':before_scores,'after_prompt_scores':scores(after_features),
                'first_step_displacement_comparison':displacement_comparison,'reused_initial_gradient':False,'resumed':True}
            write(f'updates/{label}.json',update);log(update);completed.append(label);features=after_features
        assert frozen_hash(student)==base_hash,'Frozen base changed'
        for path,expected in protected.items():
            if hashlib.sha256((out/path).read_bytes()).hexdigest()!=expected:raise ValueError(f'Original small-step artifact changed: {path}')
        for path,expected in source_hashes.items():
            if hashlib.sha256((root/path).read_bytes()).hexdigest()!=expected:raise ValueError(f'Primary source artifact changed: {path}')
        original_elapsed=0.
        if (out/'progress.jsonl').exists():
            for line in (out/'progress.jsonl').read_text().splitlines():
                try:original_elapsed=max(original_elapsed,json.loads(line).get('elapsed_seconds',0))
                except json.JSONDecodeError:pass
        result={'scope':provenance['scope'],'experiment_label':'OT small-step full-gradient control',
            'completed_labels':completed,'updates':3,'resumed_updates':2,
            'full_forward_steps':10,'differentiated_steps':10,'preservation_weight':.01,'learning_rate':1e-8,
            'teacher_counts':provenance['teacher_counts'],'student_counts_each_update':provenance['teacher_counts'],
            'seconds':original_elapsed+time.monotonic()-started,'resume_seconds':time.monotonic()-started,
            'frozen_base_unchanged':True,'source_artifacts_unchanged':True,'strict_deterministic_errors':True,
            'geometry_scope':provenance['geometry_scope'],'resumed_after_spot_preemption':True,
            'resume_provenance':'resume-provenance.json','saved_step1_features_bitwise_reproduced':True,
            'all_original_small_step_artifacts_unchanged':True}
        write('complete.json',result);write('resume-complete.json',result)
    except BaseException as error:
        write('resume-partial.json',{'phase':phase,'completed_labels':completed,
            'error':f'{type(error).__name__}: {error}','seconds':time.monotonic()-started,'complete':False})
        raise

if __name__=='__main__':main()
