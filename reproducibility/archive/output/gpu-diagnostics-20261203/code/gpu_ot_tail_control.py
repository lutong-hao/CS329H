"""OT truncated-gradient control: full10-step forward, last2-step differentiation.

Three fresh Adam updates, lambda=.01, same original100-image ragged fixed batch,
all teacher targets, frozen four-prompt geometry, original initialization/seeds.
The first eight denoising steps are recomputed at current parameters but detached
from the backward graph. This is an approximate/surrogate parameter gradient,
NOT the exact derivative of the full10-step objective. Actual before/after losses
and held-out-noise scores always use the full10-step sampler. No reward selection.
The original full-gradient lambda=.01 arm remains the primary experiment.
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


def validate_horizon(total_steps,gradient_steps):
    if type(total_steps) is not int or type(gradient_steps) is not int or not 1<=gradient_steps<=total_steps:
        raise ValueError('Gradient horizon must be an integer within the full forward horizon')
    return total_steps-gradient_steps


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
    ap.add_argument('--output',type=Path,default=Path('/opt/cs329h/results/ot-tail-control'))
    ap.add_argument('--max-seconds',type=float,default=1800)
    ap.add_argument('--replay-tolerance',type=float,default=1e-4)
    args=ap.parse_args();root=args.source;out=args.output;out.mkdir(parents=True,exist_ok=True)
    if (out/'complete.json').exists() or (out/'progress.jsonl').exists():raise RuntimeError('Use a fresh output directory for this fresh-initialization control')
    if not (root/'complete.json').exists():raise RuntimeError('Primary comparison must complete first')
    provenance=json.loads((root/'provenance.json').read_text());cfg=Config(**provenance['config'])
    original_config=cfg.to_dict();cfg.gradient_steps=2;cfg.preservation_weight=.01;cfg.updates=3;cfg.output=str(out)
    if cfg.student_steps!=10 or cfg.precision!='fp32' or cfg.learning_rate!=1e-5 or cfg.max_grad_norm!=1.:
        raise ValueError('Unexpected original sampler/optimizer configuration')
    cutoff=validate_horizon(cfg.student_steps,cfg.gradient_steps)
    if hashlib.sha256(Path('gpu_ot_comparison.py').read_bytes()).hexdigest()!=provenance['script_sha256']:
        raise ValueError('Primary objective/replay helper code changed')
    for path,expected in provenance['source_hashes'].items():
        if hashlib.sha256(Path(path).read_bytes()).hexdigest()!=expected:raise ValueError(f'Original model/objective code changed: {path}')
    if str(torch.__version__)!=provenance['torch']:raise ValueError('PyTorch version differs from primary')
    protected=['complete.json','provenance.json','geometry.pt','fixed-inputs.pt','shared-step1-state.pt','common-step1-adam-displacement.pt',
        'updates/common-step1.json','evaluations/base-training.json','evaluations/base-heldout-noise.json']
    hashes={p:hashlib.sha256((root/p).read_bytes()).hexdigest() for p in protected}
    fixed=torch.load(root/'fixed-inputs.pt',weights_only=True,map_location='cpu')
    bank=torch.load(root/'geometry.pt',weights_only=True,map_location='cpu')
    endpoint=torch.load(root/'shared-step1-state.pt',weights_only=True,map_location='cpu')['parameters']
    saved_delta=torch.load(root/'common-step1-adam-displacement.pt',weights_only=True,map_location='cpu')['delta']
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
        if time.monotonic()-started>args.max_seconds:raise TimeoutError('Truncated-gradient OT control runtime cap reached')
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
        optimizer=torch.optim.AdamW(params,lr=1e-5,weight_decay=0)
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
        write('provenance.json',{'scope':__doc__,'experiment_label':'OT truncated-gradient control','primary_source':str(root),
            'source_file_hashes':hashes,'source_script_sha256':provenance['script_sha256'],
            'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'original_config':original_config,'config':cfg.to_dict(),
            'full_forward_steps':10,'differentiated_tail_steps':2,'detached_prefix_steps':cutoff,'preservation_weight':.01,
            'teacher_counts':provenance['teacher_counts'],'student_counts_each_update':provenance['teacher_counts'],
            'geometry_scope':provenance['geometry_scope'],'geometry_refitted':False,'train_seeds':train_seeds,'heldout_seeds':held_seeds,
            'fresh_original_initialization_verified':True,'fresh_adam':True,'torch':torch.__version__,'gpu':torch.cuda.get_device_name(),
            'policy':policy,'effective_numerics':numerics_settings(),'frozen_unet_sha256':base_hash,
            'baseline_policy':'Reuse protected primary baseline features/scores; every first-step image is regenerated and checked during replay before any update.',
            'gradient_caveat':'g_tail ignores dependence of the first8 denoising steps on parameters. g_tail dot Adam displacement is a surrogate diagnostic, not the exact full-objective first-order prediction.',
            'evaluation_caveat':'Three short updates on one fixed100-image batch, four training prompts. Held-out noises on those same prompts are not unseen-prompt generalization.',
            'selection':'No reward-based step choice, no line search, no gradient-horizon selection from held-out results.'})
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
        for step in range(1,4):
            label=f'tail2-lambda0.01-step{step}';phase=label+'-vjp';tick=time.monotonic()
            c=weighted_feature_cotangents(features,refs,targets,geometry,.01,cfg.epsilon)
            before_scores=scores(features)
            torch.save({'features':[f.cpu() for f in features],'transport_cotangents':[g.cpu() for g in c['transport_grads']],
                'preservation_cotangents':[g.cpu() for g in c['preservation_grads']],'total_cotangents':[g.cpu() for g in c['total_grads']]},out/f'{label}-before-features.pt')
            total=torch.zeros(sum(p.numel() for p in params));prompt_vectors=[];rows=[];per_prompt=[];max_error=0
            torch.cuda.reset_peak_memory_stats()
            for i,seedlist in enumerate(train_seeds):
                subtotal=torch.zeros_like(total)
                for j,seed in enumerate(seedlist):
                    check_time();im=student.sample(student.noise(seed),conditions[i],2,checkpointing=True)
                    f=reward.encode_images(im,checkpointing=True)
                    error=float((f.detach()-features[i][j:j+1]).abs().max());max_error=max(max_error,error)
                    if error>args.replay_tolerance:raise ValueError('Full10 forward differs between graph-free generation and tail replay')
                    raw=torch.autograd.grad(f,params,grad_outputs=c['total_grads'][i][j:j+1],allow_unused=True)
                    vector=flat(raw,params)
                    if not torch.isfinite(vector).all():raise FloatingPointError('Non-finite tail-gradient VJP')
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
            grad={'label':label,'components':False,'gradient_meaning':'Approximate last2-step gradient of transport + .01*preservation',
                'full_forward_steps':10,'differentiated_steps':2,'per_image':rows,'per_prompt':per_prompt,'global':vector_stats(total),
                'seconds':time.monotonic()-tick,'max_feature_replay_error':max_error,'peak_gpu_gb':torch.cuda.max_memory_allocated()/1e9,
                'coherence':float(total.double().norm())/norm_sum if norm_sum else None,
                'top5_image_gradient_energy_fraction':sum(energy[:5])/sum(energy) if sum(energy)>0 else None,
                'prompt_gradient_cosines':[[vector_stats(a[0],b[0])['cosine'] for b in prompt_vectors] for a in prompt_vectors]}
            write(f'gradients/{label}.json',grad);torch.save({'components':False,'vectors':[total],'per_prompt_vectors':prompt_vectors},out/f'{label}-parameter-gradients.pt')
            phase=label+'-update';before_flat=torch.cat([p.detach().reshape(-1).cpu() for p in params])
            optimizer.zero_grad(set_to_none=True);assign_flat(params,total);norm=torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True);optimizer.step()
            if len(optimizer.state)!=len(params) or any(float(optimizer.state[p]['step'])!=step for p in params):raise ValueError('Unexpected Adam update count')
            after_flat=torch.cat([p.detach().reshape(-1).cpu() for p in params]);delta=after_flat-before_flat
            torch.save({'delta':delta,'parameter_shapes':[list(p.shape) for p in params]},out/f'{label}-adam-displacement.pt')
            dest=out/'adapters'/label;dest.mkdir(parents=True,exist_ok=True)
            student.pipe.save_lora_weights(str(dest),unet_lora_layers=convert_state_dict_to_diffusers(get_peft_model_state_dict(student.pipe.unet)),safe_serialization=True)
            torch.save(snapshot(params,optimizer),dest/'training-state.pt')
            write(f'updates/{label}-pending-evaluation.json',{'label':label,'step':step,'checkpoint_saved':True,'full_forward_steps':10,'differentiated_steps':2})
            phase=label+'-evaluation';after_features=collect(train_seeds,label+'-training')
            # Persist newly generated full-batch features before held-out evaluation.
            torch.save({'features':[f.cpu() for f in after_features]},out/f'{label}-after-features.pt')
            after=weighted_feature_cotangents(after_features,refs,targets,geometry,.01,cfg.epsilon)
            collect(held_seeds,label+'-heldout-noise')
            predicted=float(delta.double()@total.double())
            update={'event':'update','label':label,'step':step,'preservation_weight':.01,'full_forward_steps':10,'differentiated_steps':2,
                'raw_gradient_norm':float(norm),'clipped_gradient_norm':min(float(norm),1.),'actual_parameter_update':vector_stats(delta,total),
                'surrogate_gradient_dot_actual_delta':predicted,'predicted_total_loss_change':predicted,
                'prediction_caveat':'This is g_tail^T delta, not the exact full-objective first-order prediction.',
                'descent_update_cosine':-vector_stats(delta,total)['cosine'] if delta.norm()>0 and total.norm()>0 else None,
                'before':{k:c[k] for k in ['transport','preservation','total','per_prompt']},
                'after':{k:after[k] for k in ['transport','preservation','total','per_prompt']},
                'before_prompt_scores':before_scores,'after_prompt_scores':scores(after_features)}
            write(f'updates/{label}.json',update);log(update);completed.append(label);features=after_features
        assert frozen_hash(student)==base_hash,'Frozen base changed'
        for path,expected in hashes.items():
            if hashlib.sha256((root/path).read_bytes()).hexdigest()!=expected:raise ValueError('Primary artifact changed')
        write('complete.json',{'scope':__doc__,'experiment_label':'OT truncated-gradient control','completed_labels':completed,'updates':3,
            'full_forward_steps':10,'differentiated_steps':2,'preservation_weight':.01,'teacher_counts':provenance['teacher_counts'],
            'student_counts_each_update':provenance['teacher_counts'],'seconds':time.monotonic()-started,'frozen_base_unchanged':True,
            'source_artifacts_unchanged':True,'strict_deterministic_errors':True,'geometry_scope':provenance['geometry_scope']})
    except BaseException as error:
        write('partial.json',{'phase':phase,'completed_labels':completed,'error':f'{type(error).__name__}: {error}','seconds':time.monotonic()-started})
        raise

if __name__=='__main__':main()
