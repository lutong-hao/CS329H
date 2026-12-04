"""Matched target-design failure-case probe after the broad primary evaluation.

Same four predeclared prompts, original model, geometry, source seeds, optimizer
and drift limits. Only the fixed OT target distribution differs. No new images
are sampled from SDXL; original SD1.5 prefixes are reused.
"""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import argparse,json,time,traceback,math,shutil
from pathlib import Path
import torch
from PIL import Image
from .runtime.config import Config
from .runtime.models import StudentSampler,PickScoreFeatures
from .runtime.numerics import strict_numerics
from .tensor_utils import flat
from .spot_controls import propose,ensure_descent,set_candidate,finish_candidate
from .weighted_target_controls import preference_weights,weighted_sinkhorn

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--output',default='output/spot512/collected/target-probe512')
 ap.add_argument('--cache',default='output/spot512/collected/spot512');ap.add_argument('--geometry',default='output/spot512/collected/main512/geometry.pt')
 ap.add_argument('--prompt-ids',default='372,0,328,63');ap.add_argument('--learning-rate',type=float,default=2.5e-5)
 ap.add_argument('--max-seconds',type=float,default=870);args=ap.parse_args();start=time.monotonic()
 out=Path(args.output);out.mkdir(parents=True,exist_ok=True);cache=Path(args.cache);load=lambda p:torch.load(p,map_location='cpu',weights_only=False)
 (out/'executed').mkdir(exist_ok=True)
 for name in ['gpu512_target_probe.py','weighted_target_controls.py','spot_controls.py','gated_sampling.py']:
  shutil.copy2(Path(__file__).parent/name,out/'executed'/name)
 bank=load(cache/'conditioning.pt');geometry=load(args.geometry);cfg=Config(**bank['config']);cfg.gradient_steps=2
 ids=[int(p) for p in args.prompt_ids.split(',')];assert len(ids)==4 and set(ids)<=set(geometry['prompt_ids'][:32])
 indices={r['prompt_id']:i for i,r in enumerate(bank['prompts'])};u=geometry['U'].double();roots={pid:geometry['local_root'][geometry['prompt_ids'].index(pid)].double() for pid in ids}
 guard_ids=geometry['prompt_ids'][::16][:8];records={pid:[load(cache/'cache'/str(pid)/f'{j:03d}.pt') for j in range(20 if pid in ids else 2)] for pid in set(ids+guard_ids)}
 refs={pid:geometry['original_features'][pid][:16].double() for pid in ids};teacher={pid:geometry['teacher_features'][pid].double() for pid in ids}
 def check(reserve=0):
  if time.monotonic()-start+reserve>args.max_seconds:raise TimeoutError('Target probe deadline reached')
 def write(name,value):
  p=out/name;p.parent.mkdir(parents=True,exist_ok=True);q=p.with_suffix(p.suffix+'.tmp');q.write_text(json.dumps(value,indent=2,allow_nan=False));q.replace(p)
 def save(name,value):
  p=out/name;p.parent.mkdir(parents=True,exist_ok=True);q=p.with_suffix(p.suffix+'.tmp');torch.save(value,q);q.replace(p)
 def log(row):print(json.dumps({'elapsed_seconds':time.monotonic()-start,**row},allow_nan=False),flush=True)
 torch.manual_seed(329);torch.set_num_threads(4)
 try:
  with strict_numerics(True):
   torch.use_deterministic_algorithms(True,warn_only=False)
   student=StudentSampler(cfg,trainable=True);reward=PickScoreFeatures(cfg);params=student.parameters()
   assert [n for n,p in student.pipe.unet.named_parameters() if p.requires_grad]==bank['parameter_names']
   student.pipe.text_encoder.to('cpu');torch.cuda.empty_cache()
   texts={pid:bank['texts'][indices[pid]:indices[pid]+1].cuda() for pid in set(ids+guard_ids)}
   target_choices={};weighted_targets={};weights={}
   with torch.no_grad():
    for pid in ids:
     st=reward.score(teacher[pid].float().cuda(),texts[pid]).cpu().double();ss=reward.score(refs[pid].float().cuda(),texts[pid]).cpu().double()
     wt,bt=preference_weights(st);ws,bs=preference_weights(ss)
     assert float(st.mean()-ss.mean())<0,'Probe cohort must have a lower-scoring uniform teacher mean'
     use_teacher=float(wt@st)>=float(ws@ss)
     weighted_targets[pid]=teacher[pid] if use_teacher else refs[pid];weights[pid]=wt if use_teacher else ws
     target_choices[pid]={'target_family':'SDXL' if use_teacher else 'original_SD1.5','uniform_teacher_gap':float(st.mean()-ss.mean()),
       'weighted_teacher_gap':float(wt@st-ss.mean()),'weighted_original_gap':float(ws@ss-ss.mean()),'selected_weights':weights[pid].tolist(),
       'effective_sample_size':float(1/weights[pid].square().sum()),'inverse_temperature':bt if use_teacher else bs}
   write('protocol.json',{'prompt_ids':ids,'selection':'First4 negative-uniform-teacher-gap prompts among the first32 expanded training banks; fixed before primary held-out results.',
       'geometry':args.geometry,'source_images_per_prompt':16,'gradient_updates_per_arm':1,'learning_rate':args.learning_rate,
       'target_choices':target_choices,'arms':['uniform_teacher','preferred_available'],'guard_prompt_ids':guard_ids,
       'new_noise_scope':'Samples16-19: excluded from this probe gradient and primary gradient updates, but included among original geometry anchors.',
       'limits':'Purposive four-prompt failure-case comparison; does not establish broad preference improvement. Both arms start at the original base, not the primary trained checkpoint.'})
   def collect(pids,offset=0,count=16,images=None):
    features={};scores=[]
    for p in params:p.requires_grad_(False)
    try:
     with torch.no_grad():
      for pid in pids:
       fs=[]
       for j in range(offset,offset+count):
        check(3);r=records[pid][j];im=student.sample(student.noise(r['seed']),bank['conditions'][pid].cuda(),2,checkpointing=False,prefix=r['prefix'].cuda())
        f=reward.encode_images(im,checkpointing=False).detach();score=float(reward.score(f,texts[pid]));fs.append(f.cpu().double())
        scores.append({'prompt_id':pid,'sample':j,'seed':r['seed'],'score':score,'base_score':r['score']})
        if images and j<offset+2:
         path=out/'images'/images/f'{pid}-{j}.png';path.parent.mkdir(parents=True,exist_ok=True)
         Image.fromarray((im[0].cpu().permute(1,2,0).numpy()*255).round().astype('uint8')).save(path)
        del f,im
       features[pid]=torch.cat(fs)
    finally:
     for p in params:p.requires_grad_(True)
    return features,scores
   def objective(features,variant):
    leaves=[features[pid].detach().requires_grad_() for pid in ids];transports=[];preservations=[];drifts=[]
    for pid,f in zip(ids,leaves):
     target=teacher[pid] if variant=='uniform_teacher' else weighted_targets[pid]
     b=torch.full((len(target),),1/len(target),dtype=torch.double) if variant=='uniform_teacher' else weights[pid]
     a=torch.full((len(f),),1/len(f),dtype=torch.double);root=roots[pid];z=(f@u)@root*(2/u.shape[1])**.5;y=(target@u)@root*(2/u.shape[1])**.5
     transports.append(weighted_sinkhorn(z,y,a,b));delta=f-refs[pid];outside=delta-(delta@u)@u.T
     preservations.append(outside.square().sum(-1).mean());drifts.append(delta.square().sum(-1))
    t=torch.stack(transports).mean();p=torch.stack(preservations).mean();total=t+.01*p;cot=torch.autograd.grad(total,leaves)
    return {'total':float(total.detach()),'transport':float(t.detach()),'preservation':float(p.detach()),
      'feature_drift_squared':float(torch.stack([d.mean() for d in drifts]).mean().detach())},dict(zip(ids,[c.detach() for c in cot]))
   # Both arms start from the identical base. Reuse each initial forward graph
   # for two exact VJPs; do not approximate one arm's cotangent by the other's.
   variants=['uniform_teacher','preferred_available'];initial_losses={};cotangents={};gradients={};gradient_records={}
   with torch.no_grad():
    for p,p0 in zip(params,bank['initial_parameters']):p.copy_(p0)
   for variant in variants:
    initial_losses[variant],cotangents[variant]=objective(refs,variant)
    gradients[variant]=torch.zeros(sum(p.numel() for p in params));gradient_records[variant]=[]
   shared_graph_checks=[]
   for pid in ids:
    for j,r in enumerate(records[pid][:16]):
     check(25);im=student.sample(student.noise(r['seed']),bank['conditions'][pid].cuda(),2,checkpointing=True,prefix=r['prefix'].cuda())
     f=reward.encode_images(im,checkpointing=True);error=float((f.detach().cpu().double()-refs[pid][j:j+1]).abs().max());assert error<=1e-6
     for vi,variant in enumerate(variants):
      image_gradient=flat(torch.autograd.grad(f,params,grad_outputs=cotangents[variant][pid][j:j+1].float().cuda(),
        allow_unused=True,retain_graph=vi<len(variants)-1),params)
      assert torch.isfinite(image_gradient).all();gradients[variant]+=image_gradient
      gradient_records[variant].append({'prompt_id':pid,'sample':j,'norm':float(image_gradient.double().norm()),'replay_error':error})
      if pid==ids[0] and j==0:shared_graph_checks.append({'variant':variant,'gradient':image_gradient.clone()})
      del image_gradient
     del im,f
    log({'event':'joint_gradient_prompt','prompt_id':pid,'arms':variants})
   # Check the optimization of graph reuse against independent full forwards.
   for row in shared_graph_checks:
    pid=ids[0];r=records[pid][0];variant=row['variant']
    im=student.sample(student.noise(r['seed']),bank['conditions'][pid].cuda(),2,checkpointing=True,prefix=r['prefix'].cuda())
    f=reward.encode_images(im,checkpointing=True)
    independent=flat(torch.autograd.grad(f,params,grad_outputs=cotangents[variant][pid][:1].float().cuda(),allow_unused=True),params)
    relative=float((independent-row['gradient']).double().norm()/independent.double().norm().clamp_min(1e-30))
    assert relative<=1e-6;row.pop('gradient');row['relative_gradient_error']=relative
    del im,f,independent
   write('shared-graph-validation.json',{'checks':shared_graph_checks,'passed':True})
   save('initial-gradients.pt',{'gradients':gradients,'initial_losses':initial_losses,'prompt_ids':ids,'parameter_names':bank['parameter_names']})
   summaries=[]
   for variant in ['uniform_teacher','preferred_available']:
    check(115)
    with torch.no_grad():
     for p,p0 in zip(params,bank['initial_parameters']):p.copy_(p0)
    opt=torch.optim.AdamW(params,lr=args.learning_rate,weight_decay=0);before=initial_losses[variant];gradient=gradients[variant];gradient_rows=gradient_records[variant]
    initial,proposed,delta,norm=propose(params,opt,gradient);delta,kind=ensure_descent(params,initial,proposed,delta,gradient)
    predicted=float(gradient.double()@flat(delta,params).double());chosen=None;trials=[];after=None;chosen_features=None;chosen_scores=None;chosen_guards=None
    for scale in [1.,.25,.0625]:
     check(30);set_candidate(params,initial,delta,scale);features,scores=collect(ids);metrics,_=objective(features,variant)
     normalized=[(features[pid]-refs[pid]).square().sum(-1)/geometry['variances'][pid] for pid in ids]
     guards,_=collect([p for p in guard_ids if p not in ids],count=2)
     guard_ratios=[float((f-geometry['original_features'][pid][:len(f)]).square().sum(-1).mean()/geometry['variances'][pid]) for pid,f in guards.items()]
     maximum_mean=max([float(d.mean()) for d in normalized]+guard_ratios);maximum_individual=max(float(d.max()) for d in normalized)
     passed=before['total']-metrics['total']>=max(1e-7,-1e-4*scale*predicted) and maximum_mean<=.01 and maximum_individual<=.05
     trial={'scale':scale,'objective':metrics,'max_checked_mean_drift_ratio':maximum_mean,'max_batch_individual_drift_ratio':maximum_individual,'required_decrease':max(1e-7,-1e-4*scale*predicted),
       'training_score_change':sum(r['score']-r['base_score'] for r in scores)/len(scores),'passed':passed}
     trials.append(trial);log({'event':'candidate','variant':variant,**trial})
     if passed:chosen=scale;after=metrics;chosen_features=features;chosen_scores=scores;chosen_guards=guards;break
    finish_candidate(params,opt,initial,proposed,delta,chosen)
    save(f'{variant}/checkpoint.pt',{'parameters':[p.detach().cpu() for p in params],'optimizer':opt.state_dict(),'config':cfg.to_dict(),'variant':variant,'step':0,'accepted':int(chosen is not None)})
    save(f'{variant}/features.pt',{'before':refs,'after':chosen_features,'guards':chosen_guards,'target_choices':target_choices})
    write(f'{variant}/training-scores.json',chosen_scores or [])
    from diffusers.utils import convert_state_dict_to_diffusers
    from peft import get_peft_model_state_dict
    student.pipe.save_lora_weights(str(out/variant/'adapter'),unet_lora_layers=convert_state_dict_to_diffusers(get_peft_model_state_dict(student.pipe.unet)),safe_serialization=True)
    write(f'{variant}/adapter/inference-policy.json',{'student_steps':10,'student_resolution':512,'cfg':7.5,'scheduler':'DDIM eta0','adapter_active_steps':[8,9]})
    new_features,new_scores=collect(ids,offset=16,count=4,images=variant+'-geometry-only-seeds');save(f'{variant}/new-noise-features.pt',new_features);write(f'{variant}/new-noise-scores.json',new_scores)
    result={'variant':variant,'accepted_scale':chosen,'before':before,'after':after,'trials':trials,'gradient_norm':norm,'proposal_kind':kind,'linear_prediction_full_scale':predicted,
       'training_score_change':sum(r['score']-r['base_score'] for r in chosen_scores)/len(chosen_scores) if chosen_scores else 0.,
       'geometry_only_seed_score_change':sum(r['score']-r['base_score'] for r in new_scores)/len(new_scores),'gradient_images':gradient_rows}
    write(f'{variant}/summary.json',result);summaries.append({k:v for k,v in result.items() if k not in ['gradient_images','trials']});log({'event':'arm_complete',**summaries[-1]})
   write('complete.json',{'arms':summaries,'seconds':time.monotonic()-start})
 except BaseException:
  write('failure.json',{'traceback':traceback.format_exc(),'seconds':time.monotonic()-start});raise
if __name__=='__main__':main()
