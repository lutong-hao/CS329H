"""Actual full-count OT/preservation comparison on four original training prompts.

Fresh four-prompt pilot geometry (not the unavailable original 1000-prompt U).
All original selected SDXL-family teacher images, same number of original-student
samples per prompt/update, 64 source-balanced geometry anchors per prompt.
Three preservation weights share initialization, fixed training noises and Adam
history through step one. Exact feature-cotangent replay limits GPU memory while
retaining the full ten-step pathwise gradient and full OT sample counts.
This short fixed-batch fit diagnostic is not a held-out-prompt training result.
"""
from __future__ import annotations
import argparse
import copy
import hashlib
import json
import math
import os
from pathlib import Path
import time
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import numpy as np
import torch
from distillation.transport import Transport, preservation


def cpu_copy(value):
    if isinstance(value,torch.Tensor):return value.detach().cpu().clone()
    if isinstance(value,dict):return {k:cpu_copy(v) for k,v in value.items()}
    if isinstance(value,list):return [cpu_copy(v) for v in value]
    if isinstance(value,tuple):return tuple(cpu_copy(v) for v in value)
    return copy.deepcopy(value)


def snapshot(params,optimizer):
    return {'parameters':[p.detach().cpu().clone() for p in params],
            'optimizer':cpu_copy(optimizer.state_dict())}


def restore(params,optimizer,state):
    if len(params)!=len(state['parameters']):raise ValueError('Parameter list changed')
    with torch.no_grad():
        for p,s in zip(params,state['parameters']):p.copy_(s.to(p.device,p.dtype))
    optimizer.load_state_dict(copy.deepcopy(state['optimizer']))
    optimizer.zero_grad(set_to_none=True)


def weighted_feature_cotangents(xs,refs,targets,geometry,preservation_weight,epsilon=.05):
    """Equal prompt weight; SamplesLoss already gives equal within-prompt weights.

    Returned cotangents include the 1/number_of_prompts factor exactly once.
    Ragged numbers of images are supported; no padded point gets OT mass.
    """
    if not len(xs)==len(refs)==len(targets):raise ValueError('Mismatched prompt banks')
    transport=Transport(epsilon)
    leaves=[x.detach().requires_grad_(True) for x in xs]
    ts=[];ps=[]
    for i,(x,ref,target) in enumerate(zip(leaves,refs,targets)):
        if x.shape!=ref.shape:raise ValueError('Reference feature shape changed')
        ids=torch.tensor([i],device=x.device,dtype=torch.long)
        ts.append(transport(x[None],target[None],geometry,ids))
        ps.append(preservation(x[None],ref[None],geometry['U']))
    total_t=torch.stack(ts).mean();total_p=torch.stack(ps).mean()
    tg=torch.autograd.grad(total_t,leaves,retain_graph=True)
    pg=torch.autograd.grad(total_p,leaves)
    return {'transport':float(total_t.detach()),'preservation':float(total_p.detach()),
        'total':float((total_t+preservation_weight*total_p).detach()),
        'transport_grads':[v.detach() for v in tg],
        'preservation_grads':[v.detach() for v in pg],
        'total_grads':[(t+preservation_weight*p).detach() for t,p in zip(tg,pg)],
        'per_prompt':[{'transport':float(t.detach()),'preservation':float(p.detach())} for t,p in zip(ts,ps)]}


def balanced_anchor_weights(teacher_count,total=64):
    if not 0<teacher_count<total:raise ValueError("Need both teacher and original anchors")
    return torch.cat([torch.full((teacher_count,),.5/teacher_count,dtype=torch.float64),torch.full((total-teacher_count,),.5/(total-teacher_count),dtype=torch.float64)])


def flat(grads,params):
    return torch.cat([(g.detach() if g is not None else torch.zeros_like(p)).reshape(-1).cpu() for g,p in zip(grads,params)])


def assign_flat(params,vector):
    offset=0
    for p in params:
        n=p.numel();p.grad=vector[offset:offset+n].reshape(p.shape).to(p.device,p.dtype).clone();offset+=n
    assert offset==vector.numel()


def vector_stats(a,b=None):
    aa=a.double();result={'norm':float(aa.norm())}
    if b is not None:
        bb=b.double();result.update(other_norm=float(bb.norm()),dot=float(aa@bb),
            cosine=float((aa@bb)/(aa.norm()*bb.norm())) if aa.norm()>0 and bb.norm()>0 else None)
    return result


def main():
    from PIL import Image
    from diffusers.utils import convert_state_dict_to_diffusers
    from peft import get_peft_model_state_dict
    from distillation.config import Config,protocol,fingerprint
    from distillation.models import StudentSampler,PickScoreFeatures
    from distillation.numerics import strict_numerics,numerics_settings
    from distillation.comparisons import geometry_matrices
    from distillation.image_preprocessing import image_tensor
    from distillation.dpo_probe import stable_seed
    from gpu_fitting_control import frozen_hash
    ap=argparse.ArgumentParser()
    ap.add_argument('--manifest',type=Path,default=Path('/opt/cs329h/ot-data/teacher-manifest.json'))
    ap.add_argument('--config',type=Path,default=Path('results/dpo-final-2026-12-03/training/checkpoint-000250/config.json'))
    ap.add_argument('--output',type=Path,default=Path('/opt/cs329h/results/ot-comparison'))
    ap.add_argument('--steps',type=int,choices=[2,3],default=3)
    ap.add_argument('--heldout-seeds',type=int,default=4)
    ap.add_argument('--max-seconds',type=float,default=9000)
    ap.add_argument('--replay-tolerance',type=float,default=1e-4)
    args=ap.parse_args();out=args.output;out.mkdir(parents=True,exist_ok=True)
    if (out/'complete.json').exists():raise RuntimeError('Output already complete; choose a fresh directory')
    def write(name,value):
        target=out/name;target.parent.mkdir(parents=True,exist_ok=True);tmp=target.with_name(target.name+'.tmp')
        tmp.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n');tmp.replace(target)
    started=time.monotonic();phase='validate';completed=[]
    def log(row):
        row={'elapsed_seconds':time.monotonic()-started,**row}
        with (out/'progress.jsonl').open('a') as f:f.write(json.dumps(row,allow_nan=False)+'\n')
        print(json.dumps(row,allow_nan=False),flush=True)
    def remaining():return args.max_seconds-(time.monotonic()-started)
    def check_time(reserve=0):
        if remaining()<reserve:raise TimeoutError(f'Bounded experiment runtime limit; reserve={reserve}s')
    data=json.loads(args.manifest.read_text());prompts=data['prompts']
    if len(prompts)!=4 or len({str(r['prompt_id']) for r in prompts})!=4:raise ValueError('Need four distinct original training prompts')
    if not all(r['split']=='train' for r in prompts):raise ValueError('Geometry/training selection must contain only original train prompts')
    counts=[len(r['teacher_images']) for r in prompts]
    if not all(14<=n<=32 for n in counts):raise ValueError('Unexpected teacher bank size')
    for r in prompts:
        for image in r['teacher_images']:
            path=args.manifest.parent/image['path']
            if hashlib.sha256(path.read_bytes()).hexdigest()!=image['sha256']:raise ValueError(f'Teacher image hash mismatch: {path}')
    cfg=Config(**json.loads(args.config.read_text()))
    cfg.precision='fp32';cfg.strict_numerics=True;cfg.student_resolution=256
    cfg.student_steps=10;cfg.gradient_steps=10;cfg.student_guidance=7.5;cfg.lora_rank=8
    cfg.learning_rate=1e-5;cfg.max_grad_norm=1.;cfg.activation_checkpointing=True
    cfg.rank=64;cfg.geometry_anchors='balanced_fill';cfg.geometry_anchor_total=64
    cfg.teacher_image_policy='student_resolution';cfg.teacher_source='cached_comparisons'
    cfg.variable_teacher_samples=True;cfg.ot_sample_policy='match_teacher';cfg.epsilon=.05
    cfg.teacher_samples=32;cfg.student_batch=32;cfg.teacher_batch=32;cfg.accumulation_steps=4
    cfg.comparison_manifest_sha256=data['source_manifest_sha256'];cfg.output=str(out)
    torch.manual_seed(329);torch.set_num_threads(4)
    try:
      with strict_numerics(True) as policy:
        torch.use_deterministic_algorithms(True,warn_only=False)
        phase='load_models';student=StudentSampler(cfg,trainable=True);reward=PickScoreFeatures(cfg)
        params=student.parameters();optimizer=torch.optim.AdamW(params,lr=1e-5,weight_decay=0)
        initial=snapshot(params,optimizer);base_hash=frozen_hash(student)
        conditions=[student.conditioning(r['prompt']) for r in prompts]
        texts=reward.encode_text([r['prompt'] for r in prompts])
        # Conditioning is fixed; frozen text encoder can leave scarce GPU memory.
        student.pipe.text_encoder.to('cpu');torch.cuda.empty_cache()
        spec=protocol(cfg,[r['prompt'] for r in prompts])
        provenance={'scope':__doc__,'config':cfg.to_dict(),'protocol':spec,'protocol_hash':fingerprint(spec),
            'teacher_manifest':data,'teacher_manifest_sha256':hashlib.sha256(args.manifest.read_bytes()).hexdigest(),
            'source_config_sha256':hashlib.sha256(args.config.read_bytes()).hexdigest(),
            'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            'source_hashes':{p:hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in ['distillation/models.py','distillation/transport.py','distillation/comparisons.py','distillation/image_preprocessing.py']},
            'torch':torch.__version__,'gpu':torch.cuda.get_device_name(),'numerical_policy':policy,
            'effective_numerics':numerics_settings(),'frozen_unet_sha256':base_hash,
            'preservation_weights':[0.,.001,.01],'teacher_counts':counts,'student_counts_each_update':counts,
            'geometry_counts':[[n,64-n] for n in counts],'geometry_source_weights':[.5,.5],
            'requested_steps':args.steps,'heldout_noise_per_prompt':args.heldout_seeds,'max_seconds':args.max_seconds,
            'geometry_scope':'Fresh H/U/Hc fitted to these four original training prompts only. Not original 1000-prompt geometry.',
            'seeds':'stable_seed(20261203, namespace, str(original_prompt_id), sample); distinct geometry/training/heldout namespaces.',
            'fairness':'Same zero-output LoRA initialization, fixed training noises, equal prompt weights, full ragged counts. Shared first step and second-step component gradients are algebraically reused; optimizer moments and parameters both restored.',
            'limitations':['Three short fixed-batch arms; held-out NOISE on the same training prompts, not held-out-prompt generalization.',
                'Full-ten-step gradients retain known finite-precision sensitivity; deterministic replay does not prove derivative accuracy.',
                'No target score filtering, no geometry refitting, no reward-selected updates.']}
        write('provenance.json',provenance)
        def seeds(namespace,i,n):return [stable_seed(20261203,namespace,str(prompts[i]['prompt_id']),j) for j in range(n)]
        train_seeds=[seeds('ot-training',i,n) for i,n in enumerate(counts)]
        held_seeds=[seeds('ot-heldout-noise',i,args.heldout_seeds) for i in range(4)]
        original_features=[];teacher_features=[];anchor_gradients=[];weights=[];teacher_scores=[]
        phase='geometry'
        with torch.no_grad():
          for i,r in enumerate(prompts):
            tf=[]
            for item in r['teacher_images']:
                pixels=image_tensor(args.manifest.parent/item['path'],cfg.student_resolution).cuda()
                tf.append(reward.encode_images(pixels,checkpointing=False).detach());del pixels
            tf=torch.cat(tf);teacher_features.append(tf)
            teacher_scores.append(reward.score(tf,texts[i:i+1]).cpu())
            originals=[]
            with student.original():
              for j,seed in enumerate(seeds('ot-geometry-original',i,64-counts[i])):
                check_time(30)
                image=student.sample(student.noise(seed),conditions[i],0,checkpointing=False)
                originals.append(reward.encode_images(image,checkpointing=False).detach());del image
            of=torch.cat(originals);original_features.append(of)
            anchors=torch.cat([tf,of]);ag=reward.gradients(anchors,texts[i:i+1].expand(64,-1))
            anchor_gradients.append(ag.cpu());weights.append(balanced_anchor_weights(counts[i]))
            log({'event':'geometry_prompt','prompt_id':r['prompt_id'],'teachers':counts[i],'originals':64-counts[i],
                'teacher_mean_score':float(teacher_scores[-1].mean()),'original_anchor_mean_score':float(reward.score(of,texts[i:i+1]).mean())})
        gg=torch.stack(anchor_gradients);ww=torch.stack(weights)
        h,ev,vectors,u,hc,roots=geometry_matrices(gg.numpy(),np.ones(4,dtype=bool),64,weights=ww.numpy())
        geometry={'U':torch.from_numpy(u).float().cuda(),'root':torch.from_numpy(roots).float().cuda(),'Hc':torch.from_numpy(hc).float().cuda()}
        bank={'protocol':spec,'protocol_hash':fingerprint(spec),'H':torch.from_numpy(h),'U':geometry['U'].cpu(),'Hc':geometry['Hc'].cpu(),'root':geometry['root'].cpu(),
            'eigenvalues':torch.from_numpy(ev.copy()),'gradients':gg,'anchor_weights':ww,
            'teacher_features':[x.cpu() for x in teacher_features],'teacher_scores':teacher_scores,
            'original_anchor_features':[x.cpu() for x in original_features], 'teacher_counts':counts,
            'prompt_ids':[r['prompt_id'] for r in prompts],'geometry_scope':'Fresh four-prompt pilot geometry'}
        torch.save(bank,out/'geometry.pt')
        local_eigen=np.linalg.eigvalsh(hc).clip(0)
        write('geometry-report.json',{'rank':64,'available_numerical_rank':int((ev>ev[0]*1e-10).sum()),'retained_gradient_energy':float(ev[:64].sum()/ev.sum()),
            'local_top_trace_fractions':(local_eigen[:,-1]/local_eigen.sum(-1)).tolist(),'local_participation_ratios':(local_eigen.sum(-1)**2/(local_eigen**2).sum(-1)).tolist(),'local_participation_ratio_definition':'trace(Hc)^2 / sum(eigenvalue^2), not entropy effective rank',
            'global_top_eigenvalues':ev[:70].tolist(),'geometry_scope':provenance['geometry_scope']})
        del original_features,gg,ww,anchor_gradients,vectors
        def collect(seed_lists,label,save_images=False):
            features=[];records=[];tick=time.monotonic()
            with torch.no_grad():
              for i,seedlist in enumerate(seed_lists):
                fs=[]
                for j,seed in enumerate(seedlist):
                    check_time(10);im=student.sample(student.noise(seed),conditions[i],0,checkpointing=False)
                    f=reward.encode_images(im,checkpointing=False).detach();fs.append(f)
                    row={'prompt_id':prompts[i]['prompt_id'],'prompt_index':i,'sample':j,'seed':seed,'score':float(reward.score(f,texts[i:i+1]))}
                    if save_images:
                        path=out/'images'/label/f'{i}-{j}.png';path.parent.mkdir(parents=True,exist_ok=True)
                        Image.fromarray((im[0].detach().cpu().permute(1,2,0).numpy()*255).round().astype('uint8')).save(path)
                        row['image_path']=str(path.relative_to(out))
                    records.append(row);del im
                features.append(torch.cat(fs))
            per_prompt_mean=[sum(r['score'] for r in records if r['prompt_index']==i)/len(seed_lists[i]) for i in range(4)]
            write(f'evaluations/{label}.json',{'label':label,'records':records,'per_prompt_mean':per_prompt_mean,
                'mean_score_equal_prompts':sum(per_prompt_mean)/len(per_prompt_mean),'seconds':time.monotonic()-tick})
            return features,records
        phase='baseline';refs,baseline_rows=collect(train_seeds,'base-training',True)
        held_ref,held_rows=collect(held_seeds,'base-heldout-noise',True)
        del held_ref
        torch.save({'train_seeds':train_seeds,'heldout_seeds':held_seeds,'original_train_features':[f.cpu() for f in refs]},out/'fixed-inputs.pt')
        latest_features=[x.clone() for x in refs]
        def score_summary(features):
            return [float(reward.score(x,texts[i:i+1]).mean()) for i,x in enumerate(features)]
        def replay(features,cotangents,label,components=False):
            """Full-image vector-Jacobian replay; cotangents already normalized."""
            tick=time.monotonic();dimension=sum(p.numel() for p in params)
            sums=[torch.zeros(dimension) for _ in range(2 if components else 1)];per_prompt=[];prompt_vectors=[];rows=[];max_difference=0
            torch.cuda.reset_peak_memory_stats()
            for i,seedlist in enumerate(train_seeds):
                subtotal=[torch.zeros(dimension) for _ in sums]
                for j,seed in enumerate(seedlist):
                    check_time(15)
                    image=student.sample(student.noise(seed),conditions[i],cfg.gradient_steps,checkpointing=True)
                    feature=reward.encode_images(image,checkpointing=True)
                    difference=float((feature.detach()-features[i][j:j+1]).abs().max());max_difference=max(max_difference,difference)
                    if difference>args.replay_tolerance:raise RuntimeError(f'Graph-free versus replay feature mismatch {difference} > {args.replay_tolerance}')
                    if components:
                        gt=torch.autograd.grad(feature,params,grad_outputs=cotangents['transport_grads'][i][j:j+1],retain_graph=True,allow_unused=True)
                        gt=flat(gt,params)
                        gp=torch.autograd.grad(feature,params,grad_outputs=cotangents['preservation_grads'][i][j:j+1],allow_unused=True)
                        gp=flat(gp,params);vectors_here=[gt,gp]
                        stats=vector_stats(gt,gp)
                    else:
                        vg=torch.autograd.grad(feature,params,grad_outputs=cotangents['total_grads'][i][j:j+1],allow_unused=True)
                        vectors_here=[flat(vg,params)];stats=vector_stats(vectors_here[0])
                    if not all(torch.isfinite(v).all() for v in vectors_here):raise FloatingPointError('Non-finite replay VJP')
                    for subtotal_k,vector in zip(subtotal,vectors_here):subtotal_k.add_(vector)
                    row={'prompt_id':prompts[i]['prompt_id'],'sample':j,'seed':seed,'feature_replay_max_abs':difference,**stats};rows.append(row)
                    if (j+1)%4==0 or j+1==len(seedlist):log({'event':'replay_progress','label':label,'prompt_index':i,'completed_prompt_images':j+1,'prompt_images':len(seedlist),'seconds':time.monotonic()-tick,'peak_gpu_gb':torch.cuda.max_memory_allocated()/1e9})
                    del image,feature,vectors_here
                for sum_k,subtotal_k in zip(sums,subtotal):sum_k.add_(subtotal_k)
                prompt_rows=[r for r in rows if r['prompt_id']==prompts[i]['prompt_id']]
                prompt_norm_sum=sum(r['norm'] for r in prompt_rows)
                prompt_energy=sorted((r['norm']**2 for r in prompt_rows),reverse=True)
                per_prompt.append({'prompt_id':prompts[i]['prompt_id'],**vector_stats(subtotal[0],subtotal[1] if components else None),
                    'coherence':float(subtotal[0].double().norm())/prompt_norm_sum if prompt_norm_sum else None,
                    'largest_image_norm_fraction':max(r['norm'] for r in prompt_rows)/prompt_norm_sum if prompt_norm_sum else None,
                    'top5_image_gradient_energy_fraction':sum(prompt_energy[:5])/sum(prompt_energy) if sum(prompt_energy)>0 else None})
                prompt_vectors.append(subtotal)
            report={'label':label,'components':components,'gradient_meaning':'Transport and unweighted preservation' if components else 'Transport + lambda*preservation',
                'per_image':rows,'per_prompt':per_prompt,'global':vector_stats(sums[0],sums[1] if components else None),
                'seconds':time.monotonic()-tick,'max_feature_replay_error':max_difference,'peak_gpu_gb':torch.cuda.max_memory_allocated()/1e9}
            norm_sum=sum(r['norm'] for r in rows)
            report['coherence']=float(sums[0].double().norm())/norm_sum if norm_sum else None
            report['coherence_definition']='Norm of summed per-image VJPs / sum of their norms; small means cancellation.'
            squared=sorted((r['norm']**2 for r in rows),reverse=True)
            report['top5_image_gradient_energy_fraction']=sum(squared[:5])/sum(squared) if sum(squared)>0 else None
            report['prompt_gradient_cosines']=[[vector_stats(a[0],b[0])['cosine'] for b in prompt_vectors] for a in prompt_vectors]
            if components:
                report['combined_lambda_diagnostics']=[]
                for lam in [0.,.001,.01]:
                    norms=[math.sqrt(max(0,r['norm']**2+lam**2*r['other_norm']**2+2*lam*r['dot'])) for r in rows]
                    combined=sums[0]+lam*sums[1]
                    report['combined_lambda_diagnostics'].append({'preservation_weight':lam,'gradient_norm':float(combined.double().norm()),'coherence':float(combined.double().norm())/sum(norms) if sum(norms)>0 else None})
            write(f'gradients/{label}.json',report)
            torch.save({'components':components,'vectors':sums,'per_prompt_vectors':prompt_vectors},out/f'{label}-parameter-gradients.pt')
            return sums,report
        def save_adapter(label):
            dest=out/'adapters'/label;dest.mkdir(parents=True,exist_ok=True)
            student.pipe.save_lora_weights(str(dest),unet_lora_layers=convert_state_dict_to_diffusers(get_peft_model_state_dict(student.pipe.unet)),safe_serialization=True)
            torch.save(snapshot(params,optimizer),dest/'training-state.pt')
        def apply_update(vector,features,lam,label,step):
            before=snapshot(params,optimizer)['parameters'];before_flat=torch.cat([p.flatten() for p in before])
            before_metrics=weighted_feature_cotangents(features,refs,teacher_features,geometry,lam,cfg.epsilon)
            optimizer.zero_grad(set_to_none=True);assign_flat(params,vector)
            raw=torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True);optimizer.step()
            after_flat=torch.cat([p.detach().reshape(-1).cpu() for p in params]);delta=after_flat-before_flat
            torch.save({'delta':delta,'parameter_shapes':[list(p.shape) for p in params]},out/f'{label}-adam-displacement.pt')
            after_features,_=collect(train_seeds,label+'-training',save_images=True)
            after_metrics=weighted_feature_cotangents(after_features,refs,teacher_features,geometry,lam,cfg.epsilon)
            collect(held_seeds,label+'-heldout-noise',save_images=True)
            row={'event':'update','label':label,'step':step,'preservation_weight':lam,'raw_gradient_norm':float(raw),'clipped_gradient_norm':min(float(raw),1.),
                'actual_parameter_update':vector_stats(delta,vector),'predicted_total_loss_change':float(delta.double()@vector.double()),
                'descent_update_cosine':-vector_stats(delta,vector)['cosine'] if delta.norm()>0 and vector.norm()>0 else None,
                'before':{k:before_metrics[k] for k in ['transport','preservation','total','per_prompt']},
                'after':{k:after_metrics[k] for k in ['transport','preservation','total','per_prompt']},
                'before_prompt_scores':score_summary(features),'after_prompt_scores':score_summary(after_features)}
            write(f'updates/{label}.json',row);log(row);save_adapter(label);completed.append(label)
            return after_features
        phase='common_step1';c=weighted_feature_cotangents(latest_features,refs,teacher_features,geometry,0.,cfg.epsilon)
        assert c['preservation']==0 and all(torch.count_nonzero(v)==0 for v in c['preservation_grads'])
        common_grads,first_timing=replay(latest_features,c,'common-step1')
        latest_features=apply_update(common_grads[0],latest_features,0.,'common-step1',1)
        shared=snapshot(params,optimizer);torch.save(shared,out/'shared-step1-state.pt')
        effective_steps=args.steps
        # Runtime selection depends ONLY on measured throughput, never rewards.
        estimated_forward_allowance=600
        estimated_remaining=(2+(3 if args.steps==3 else 0))*first_timing['seconds']*1.15+estimated_forward_allowance
        if args.steps==3 and estimated_remaining>remaining():effective_steps=2
        write('runtime-plan.json',{'requested_steps':args.steps,'effective_steps_per_arm':effective_steps,
            'measured_full_gradient_seconds':first_timing['seconds'],'remaining_seconds':remaining(),
            'estimated_three_step_remaining_seconds':estimated_remaining,
            'selection_basis':'Measured throughput/runtime cap only; no reward or held-out selection.'})
        if 2*first_timing['seconds']*1.1+300>remaining():raise TimeoutError('Insufficient bounded time for fair shared component-gradient comparison; saved common checkpoint')
        phase='shared_step2_components';c=weighted_feature_cotangents(latest_features,refs,teacher_features,geometry,0.,cfg.epsilon)
        components,component_report=replay(latest_features,c,'shared-step2-components',components=True)
        branches=[]
        for lam in [0.,.001,.01]:
            restore(params,optimizer,shared);label=f'lambda{lam:g}-step2';phase=label
            combined=components[0]+lam*components[1]
            features=apply_update(combined,latest_features,lam,label,2)
            branches.append((lam,snapshot(params,optimizer),features))
        if effective_steps==3:
            if 3*first_timing['seconds']*1.15+300>remaining():
                effective_steps=2;log({'event':'runtime_adaptation','effective_steps_per_arm':2,'reason':'Updated remaining runtime insufficient for all three third steps; stopping all arms equally at two.'})
            else:
              for lam,state,features in branches:
                restore(params,optimizer,state);label=f'lambda{lam:g}-step3';phase=label
                c=weighted_feature_cotangents(features,refs,teacher_features,geometry,lam,cfg.epsilon)
                gradient,_=replay(features,c,label)
                apply_update(gradient[0],features,lam,label,3)
        assert frozen_hash(student)==base_hash,'Frozen UNet changed'
        write('complete.json',{'scope':__doc__,'completed_labels':completed,'steps_per_arm':effective_steps,'preservation_weights':[0.,.001,.01],
            'teacher_counts':counts,'student_counts_each_update':counts,'seconds':time.monotonic()-started,'frozen_base_unchanged':True,
            'strict_deterministic_errors':True,'geometry_scope':provenance['geometry_scope']})
    except BaseException as error:
        write('partial.json',{'phase':phase,'error':f'{type(error).__name__}: {error}','completed_labels':completed,'seconds':time.monotonic()-started,'complete':False})
        raise

if __name__=='__main__':main()
