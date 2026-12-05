"""Secondary full-gradient OT control at actual AdamW learning rate 1e-8.

Three fresh updates, lambda=.01, same original100-image ragged fixed batch,
all teacher targets, frozen four-prompt geometry, original initialization/seeds.
All10 denoising steps are differentiated. The saved exact initial full gradient
is reused after input/source/initialization and full100-feature checks; updates
2 and3 recompute full gradients. Adam starts empty and advances normally.
The learning rate was selected from the training-objective step-scale probe
(alpha=.001 of the original lr1e-5 first displacement), never held-out scores.
A real low-lr Adam step can differ from interpolating an old FP32 displacement.
The original full-gradient lr1e-5 lambda=.01 arm remains the primary experiment.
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


def validate_saved_initial_gradient(saved, report, prompts, train_seeds, params):
    """Validate a previously computed full-batch gradient without changing it."""
    if saved.get('components') is not False or report.get('components') is not False:
        raise ValueError('Expected one combined initial gradient')
    if report.get('label')!='common-step1' or len(prompts)!=len(train_seeds):
        raise ValueError('Unexpected initial-gradient provenance')
    expected=[(row['prompt_id'],j,seed) for row,seeds in zip(prompts,train_seeds) for j,seed in enumerate(seeds)]
    actual=[(row['prompt_id'],row['sample'],row['seed']) for row in report['per_image']]
    if actual!=expected or len(set(expected))!=len(expected):
        raise ValueError('Initial gradient prompt/sample/seed identities differ')
    if any(row['feature_replay_max_abs']!=0 for row in report['per_image']):
        raise ValueError('Original initial feature replay was not exact')
    vectors=saved.get('vectors',[]);per_prompt=saved.get('per_prompt_vectors',[])
    if len(vectors)!=1 or len(per_prompt)!=len(prompts) or any(len(v)!=1 for v in per_prompt):
        raise ValueError('Initial gradient vector structure differs')
    n=sum(p.numel() for p in params)
    dtype=params[0].dtype
    if any(p.dtype!=dtype for p in params):raise ValueError('Mixed parameter dtypes unsupported')
    for v in vectors+[row[0] for row in per_prompt]:
        if v.ndim!=1 or v.numel()!=n or v.dtype!=dtype or not torch.isfinite(v).all():
            raise ValueError('Malformed or non-finite saved gradient')
    total=vectors[0]
    reconstructed=torch.zeros_like(total)
    for row in per_prompt:reconstructed.add_(row[0])
    if not torch.equal(total,reconstructed):raise ValueError('Saved gradient differs from sum of prompt gradients')
    norm=float(total.double().norm())
    if abs(norm-report['global']['norm'])>max(1e-12,1e-7*norm):
        raise ValueError('Initial gradient norm differs from recorded report')
    if len(report['per_prompt'])!=len(prompts):raise ValueError('Initial prompt report count differs')
    for prompt,vector,row in zip(prompts,per_prompt,report['per_prompt']):
        prompt_norm=float(vector[0].double().norm())
        if row['prompt_id']!=prompt['prompt_id'] or abs(prompt_norm-row['norm'])>max(1e-12,1e-7*prompt_norm):
            raise ValueError('Initial prompt gradient report differs')
    return {'images':len(expected),'prompts':len(prompts),'gradient_norm':norm,
            'exact_prompt_vector_sum':True,'exact_original_feature_replay':True}


def apply_adam_update(params, optimizer, gradient, max_grad_norm=1.):
    """Apply one real optimizer step and return its measured parameter delta."""
    from gpu_ot_comparison import assign_flat
    if gradient.ndim!=1 or gradient.numel()!=sum(p.numel() for p in params) or not torch.isfinite(gradient).all():
        raise ValueError('Malformed update gradient')
    before=torch.cat([p.detach().reshape(-1).cpu() for p in params])
    optimizer.zero_grad(set_to_none=True);assign_flat(params,gradient)
    norm=torch.nn.utils.clip_grad_norm_(params,max_grad_norm,error_if_nonfinite=True)
    optimizer.step()
    after=torch.cat([p.detach().reshape(-1).cpu() for p in params])
    return after-before,float(norm)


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
    ap.add_argument('--output',type=Path,default=Path('/opt/cs329h/results/ot-small-step-control'))
    ap.add_argument('--max-seconds',type=float,default=2400)
    ap.add_argument('--replay-tolerance',type=float,default=1e-4)
    args=ap.parse_args();root=args.source;out=args.output;out.mkdir(parents=True,exist_ok=True)
    if (out/'complete.json').exists() or (out/'progress.jsonl').exists():raise RuntimeError('Use a fresh output directory for this fresh-initialization control')
    if not (root/'complete.json').exists():raise RuntimeError('Primary comparison must complete first')
    provenance=json.loads((root/'provenance.json').read_text());cfg=Config(**provenance['config'])
    original_config=cfg.to_dict()
    if cfg.student_steps!=10 or cfg.precision!='fp32' or cfg.learning_rate!=1e-5 or cfg.max_grad_norm!=1.:
        raise ValueError('Unexpected original sampler/optimizer configuration')
    if cfg.seed!=329 or cfg.gradient_steps!=10:raise ValueError('Expected original full10-gradient setup and seed329')
    cfg.gradient_steps=10;cfg.preservation_weight=.01;cfg.updates=3;cfg.learning_rate=1e-8;cfg.output=str(out)
    if hashlib.sha256(Path('gpu_ot_comparison.py').read_bytes()).hexdigest()!=provenance['script_sha256']:
        raise ValueError('Primary objective/replay helper code changed')
    for path,expected in provenance['source_hashes'].items():
        if hashlib.sha256(Path(path).read_bytes()).hexdigest()!=expected:raise ValueError(f'Original model/objective code changed: {path}')
    if str(torch.__version__)!=provenance['torch']:raise ValueError('PyTorch version differs from primary')
    protected=['complete.json','provenance.json','geometry.pt','fixed-inputs.pt','shared-step1-state.pt','common-step1-adam-displacement.pt',
        'updates/common-step1.json','evaluations/base-training.json','evaluations/base-heldout-noise.json',
        'common-step1-parameter-gradients.pt','gradients/common-step1.json']
    hashes={p:hashlib.sha256((root/p).read_bytes()).hexdigest() for p in protected}
    fixed=torch.load(root/'fixed-inputs.pt',weights_only=True,map_location='cpu')
    bank=torch.load(root/'geometry.pt',weights_only=True,map_location='cpu')
    endpoint=torch.load(root/'shared-step1-state.pt',weights_only=True,map_location='cpu')['parameters']
    saved_delta_file=torch.load(root/'common-step1-adam-displacement.pt',weights_only=True,map_location='cpu')
    saved_delta=saved_delta_file['delta']
    saved_gradient=torch.load(root/'common-step1-parameter-gradients.pt',weights_only=True,map_location='cpu')
    saved_gradient_report=json.loads((root/'gradients/common-step1.json').read_text())
    prompts=provenance['teacher_manifest']['prompts'];train_seeds=fixed['train_seeds'];held_seeds=fixed['heldout_seeds']
    if len(prompts)!=4 or [len(s) for s in train_seeds]!=provenance['teacher_counts']:raise ValueError('Full original input counts changed')
    started=time.monotonic();phase='initialize';completed=[]
    def write(name,value):
        target=out/name;target.parent.mkdir(parents=True,exist_ok=True);tmp=target.with_name(target.name+'.tmp')
        tmp.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n');tmp.replace(target)
    def log(row):
        row={'elapsed_seconds':time.monotonic()-started,**row}
        with (out/'progress.jsonl').open('a') as f:f.write(json.dumps(row,allow_nan=False)+'\n')
        print(json.dumps(row,allow_nan=False),flush=True)
    def check_time():
        if time.monotonic()-started>args.max_seconds:raise TimeoutError('Small-step OT control runtime cap reached')
    torch.manual_seed(329);torch.set_num_threads(4)
    try:
      with strict_numerics(True) as policy:
        torch.use_deterministic_algorithms(True,warn_only=False)
        student=StudentSampler(cfg,trainable=True);reward=PickScoreFeatures(cfg);params=student.parameters()
        initial=[p.detach().cpu().clone() for p in params]
        if len(initial)!=len(endpoint) or any(a.shape!=b.shape or a.dtype!=b.dtype for a,b in zip(initial,endpoint)):
            raise ValueError('Primary parameter layout changed')
        actual_delta=torch.cat([(after-before).reshape(-1) for before,after in zip(initial,endpoint)])
        if not torch.equal(actual_delta,saved_delta):raise ValueError('Fresh initialization differs from original Adam step reconstruction')
        if saved_delta_file['parameter_shapes']!=[list(p.shape) for p in params]:raise ValueError('Original saved parameter shapes differ')
        gradient_validation=validate_saved_initial_gradient(saved_gradient,saved_gradient_report,prompts,train_seeds,params)
        optimizer=torch.optim.AdamW(params,lr=cfg.learning_rate,weight_decay=0)
        if optimizer.state:raise ValueError('This arm must start with fresh Adam state')
        base_hash=frozen_hash(student)
        if base_hash!=provenance['frozen_unet_sha256']:raise ValueError('Frozen base differs from primary')
        conditions=[student.conditioning(r['prompt']) for r in prompts];texts=reward.encode_text([r['prompt'] for r in prompts])
        student.pipe.text_encoder.to('cpu');torch.cuda.empty_cache()
        refs=[f.cuda() for f in fixed['original_train_features']];targets=[f.cuda() for f in bank['teacher_features']]
        geometry={k:bank[k].cuda() for k in ['U','Hc','root']}
        features=[f.clone() for f in refs]
        c=weighted_feature_cotangents(features,refs,targets,geometry,.01,cfg.epsilon)
        first=json.loads((root/'updates/common-step1.json').read_text())
        if abs(c['transport']-first['before']['transport'])>1e-7 or c['preservation']!=0:raise ValueError('Initial full OT objective differs')
        write('provenance.json',{'scope':__doc__,'experiment_label':'OT small-step full-gradient control','primary_source':str(root),
            'source_file_hashes':hashes,'source_script_sha256':provenance['script_sha256'],
            'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'original_config':original_config,'config':cfg.to_dict(),
            'full_forward_steps':10,'differentiated_steps':10,'detached_prefix_steps':0,'preservation_weight':.01,'learning_rate':cfg.learning_rate,
            'teacher_counts':provenance['teacher_counts'],'student_counts_each_update':provenance['teacher_counts'],
            'geometry_scope':provenance['geometry_scope'],'geometry_refitted':False,'train_seeds':train_seeds,'heldout_seeds':held_seeds,
            'fresh_original_initialization_verified':True,'fresh_adam':True,'torch':torch.__version__,'gpu':torch.cuda.get_device_name(),
            'policy':policy,'effective_numerics':numerics_settings(),'frozen_unet_sha256':base_hash,
            'baseline_policy':'Regenerate all100 initial images before reusing the saved initial full gradient; require exact feature equality against the protected original feature bank.',
            'reused_initial_gradient_validation':gradient_validation,
            'first_gradient_source':'common-step1-parameter-gradients.pt; fresh Adam state, no old optimizer state reused',
            'gradient_caveat':'All10 denoising steps differentiated; g dot actual Adam delta is the full-objective first-order prediction. FP32 rounding and higher-order terms can make actual finite changes differ.',
            'evaluation_caveat':'Three short updates on one fixed100-image batch, four training prompts. Held-out noises on those same prompts are not unseen-prompt generalization.',
            'selection':'Three updates at fixed lr1e-8 predeclared; chosen from alpha=.001 training-objective scale diagnostic only. No held-out choice, reward selection, or line search.',
            'tiny_update_caveat':'A real Adam step at lr1e-8 is not guaranteed bitwise equal to alpha=.001 times the saved lr1e-5 parameter displacement.'})
        for name in ['base-training','base-heldout-noise']:
            write(f'evaluations/{name}.json',json.loads((root/f'evaluations/{name}.json').read_text()))
        torch.save(snapshot(params,optimizer),out/'initial-training-state.pt')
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
        phase='baseline-reproduction'
        baseline_features=collect(train_seeds,'base-reproduction-training')
        baseline_error=max(float((a-b).abs().max()) for a,b in zip(baseline_features,refs))
        if baseline_error!=0:raise ValueError(f'Exact baseline features required for gradient reuse; error={baseline_error}')
        baseline_evaluation=json.loads((out/'evaluations/base-reproduction-training.json').read_text())
        original_evaluation=json.loads((root/'evaluations/base-training.json').read_text())
        expected_scores={(r['prompt_id'],r['seed']):r['score'] for r in original_evaluation['records']}
        reproduced_scores={(r['prompt_id'],r['seed']):r['score'] for r in baseline_evaluation['records']}
        if expected_scores.keys()!=reproduced_scores.keys():raise ValueError('Initial score input identities differ')
        score_error=max(abs(reproduced_scores[k]-expected_scores[k]) for k in expected_scores)
        if score_error>1e-4:raise ValueError('Initial per-image scores do not reproduce')
        write('initial-validation.json',{'gradient':gradient_validation,'baseline_features_max_abs':baseline_error,
            'per_image_score_max_abs':score_error,'original_initial_displacement_exactly_reproduced':True,
            'fresh_optimizer_state_empty':not bool(optimizer.state),'initial_preservation':c['preservation']})
        torch.save({'features':[f.cpu() for f in baseline_features]},out/'baseline-reproduced-features.pt')
        features=baseline_features
        for step in range(1,4):
            label=f'full10-lr1e-8-lambda0.01-step{step}';phase=label+'-vjp';tick=time.monotonic()
            c=weighted_feature_cotangents(features,refs,targets,geometry,.01,cfg.epsilon)
            before_scores=scores(features)
            torch.save({'features':[f.cpu() for f in features],'transport_cotangents':[g.cpu() for g in c['transport_grads']],
                'preservation_cotangents':[g.cpu() for g in c['preservation_grads']],'total_cotangents':[g.cpu() for g in c['total_grads']]},out/f'{label}-before-features.pt')
            if step==1:
                if c['preservation']!=0 or any(torch.count_nonzero(g) for g in c['preservation_grads']):
                    raise ValueError('Initial preservation gradient must be zero for full-gradient reuse')
                total=saved_gradient['vectors'][0].clone()
                prompt_vectors=[[v.clone() for v in row] for row in saved_gradient['per_prompt_vectors']]
                grad=json.loads(json.dumps(saved_gradient_report))
                grad.update({'label':label,'gradient_meaning':'Saved initial full10 gradient, identical to lambda=.01 total because initial preservation gradient is exactly zero',
                    'full_forward_steps':10,'differentiated_steps':10,'reused_from_primary':True,
                    'source_gradient_sha256':hashes['common-step1-parameter-gradients.pt'],
                    'source_gradient_report_sha256':hashes['gradients/common-step1.json'],
                    'original_compute_seconds':saved_gradient_report['seconds'],'seconds':0.,
                    'baseline_feature_reproduction_max_abs':baseline_error})
            else:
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
            phase=label+'-update';delta,norm=apply_adam_update(params,optimizer,total,1.)
            if len(optimizer.state)!=len(params) or any(float(optimizer.state[p]['step'])!=step for p in params):raise ValueError('Unexpected Adam update count')
            torch.save({'delta':delta,'parameter_shapes':[list(p.shape) for p in params]},out/f'{label}-adam-displacement.pt')
            displacement_comparison=None
            if step==1:
                interpolated_delta=.001*saved_delta
                difference=delta-interpolated_delta
                displacement_comparison={'comparison':'actual fresh Adam lr1e-8 minus .001*original lr1e-5 displacement',
                    'max_abs':float(difference.abs().max()),'difference_norm':float(difference.double().norm()),
                    'relative_l2':float(difference.double().norm()/interpolated_delta.double().norm()),
                    'exactly_equal':torch.equal(delta,interpolated_delta)}
                write('first-step-displacement-comparison.json',displacement_comparison)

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
                'first_step_displacement_comparison':displacement_comparison,'reused_initial_gradient':step==1}
            write(f'updates/{label}.json',update);log(update);completed.append(label);features=after_features
        assert frozen_hash(student)==base_hash,'Frozen base changed'
        for path,expected in hashes.items():
            if hashlib.sha256((root/path).read_bytes()).hexdigest()!=expected:raise ValueError('Primary artifact changed')
        write('complete.json',{'scope':__doc__,'experiment_label':'OT small-step full-gradient control','completed_labels':completed,'updates':3,
            'full_forward_steps':10,'differentiated_steps':10,'preservation_weight':.01,'teacher_counts':provenance['teacher_counts'],
            'student_counts_each_update':provenance['teacher_counts'],'seconds':time.monotonic()-started,'frozen_base_unchanged':True,
            'source_artifacts_unchanged':True,'strict_deterministic_errors':True,'learning_rate':cfg.learning_rate,'geometry_scope':provenance['geometry_scope']})
    except BaseException as error:
        write('partial.json',{'phase':phase,'completed_labels':completed,'error':f'{type(error).__name__}: {error}','seconds':time.monotonic()-started})
        raise

if __name__=='__main__':main()
