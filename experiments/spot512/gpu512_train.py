"""Measured-objective SPOT optimization with cached original prefixes.

gated: adapters active ONLY at final2 DDIM steps; cached prefixes are exact for
this model, even after updates. shared_tail: adapters active at all10, derivative
truncated at final2. shared_full: all10 active and differentiated.
All line searches evaluate the actual respective forward model. No teacher
generation, reward-based sample filtering, or held-out model selection.
"""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import argparse,json,time,hashlib,traceback,math
from pathlib import Path
import torch
from PIL import Image
from .runtime.config import Config
from .runtime.models import StudentSampler,PickScoreFeatures
from .runtime.numerics import strict_numerics
from .runtime.image_preprocessing import image_tensor
from .tensor_utils import flat,validate_cache_config
from .spot_controls import loss_and_cotangents,metric_roots,propose,set_candidate,finish_candidate,ensure_descent
from .resume_utils import fingerprint,restore_checkpoint

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--output',required=True);ap.add_argument('--manifest',default='data/spot512/teacher-manifest.json')
 ap.add_argument('--cache',default='output/spot512/collected/spot512');ap.add_argument('--prompts',type=int,default=4)
 ap.add_argument('--samples',type=int,default=16);ap.add_argument('--batch-prompts',type=int,default=4);ap.add_argument('--epochs',type=int,default=1)
 ap.add_argument('--variants',default='gated_local,gated_pooled');ap.add_argument('--learning-rate',type=float,default=1e-4)
 ap.add_argument('--max-seconds',type=float,default=3000);ap.add_argument('--geometry-min',type=int,default=16)
 ap.add_argument('--evaluate-heldout',action='store_true');ap.add_argument('--pilot-repeat',type=int,default=1)
 ap.add_argument('--max-steps',type=int,default=0,help='Optional update cap while retaining the full declared training-only geometry pool')
 ap.add_argument('--teacher-encode-batch',type=int,default=8)
 ap.add_argument('--resume-checkpoint');ap.add_argument('--resume-learning-rate',type=float)
 ap.add_argument('--guard-prompts',type=int,default=8);ap.add_argument('--guard-samples',type=int,default=2)
 ap.add_argument('--check-gradient',action='store_true')
 ap.add_argument('--compare-always-on-first-step',action='store_true')
 ap.add_argument('--compare-sample-counts',action='store_true')
 args=ap.parse_args()
 if args.resume_checkpoint and ',' in args.variants:raise ValueError('Resume exactly one variant at a time')
 if args.resume_learning_rate is not None and (not args.resume_checkpoint or args.resume_learning_rate<=0):raise ValueError('Positive resume learning rate requires a checkpoint')
 out=Path(args.output);out.mkdir(parents=True,exist_ok=True);cache=Path(args.cache);start=time.monotonic()
 def write(name,value):
  p=out/name;p.parent.mkdir(parents=True,exist_ok=True);q=p.with_suffix(p.suffix+'.tmp');q.write_text(json.dumps(value,indent=2,allow_nan=False));q.replace(p)
 def save(name,value):
  p=out/name;p.parent.mkdir(parents=True,exist_ok=True);q=p.with_suffix(p.suffix+'.tmp');torch.save(value,q);q.replace(p)
 def log(row):
  row={'elapsed_seconds':time.monotonic()-start,**row};print(json.dumps(row,allow_nan=False),flush=True)
  with (out/'progress.jsonl').open('a') as f:f.write(json.dumps(row,allow_nan=False)+'\n')
 def check(reserve=0):
  if time.monotonic()-start+reserve>args.max_seconds:raise TimeoutError('Experiment time bound; no further GPU work')
 bank=torch.load(cache/'conditioning.pt',map_location='cpu',weights_only=False)
 cfg=Config(**bank['config']);validate_cache_config(cfg);cfg.gradient_steps=2
 selected=[r for r in bank['prompts'] if r['split']=='train'][:args.prompts];ids=[r['prompt_id'] for r in selected]
 data=json.loads(Path(args.manifest).read_text());teachers={r['prompt_id']:r for r in data['prompts']}
 assert all(pid in teachers for pid in ids),'Missing complete teacher banks'
 cfg.learning_rate=args.learning_rate;cfg.preservation_weight=.01
 torch.manual_seed(329);torch.set_num_threads(4)
 try:
  with strict_numerics(True):
   torch.use_deterministic_algorithms(True,warn_only=False)
   student=StudentSampler(cfg,trainable=True);reward=PickScoreFeatures(cfg);params=student.parameters()
   assert len(params)==len(bank['initial_parameters'])
   assert [n for n,p in student.pipe.unet.named_parameters() if p.requires_grad]==bank['parameter_names']
   with torch.no_grad():
    for p,p0 in zip(params,bank['initial_parameters']):p.copy_(p0)
   student.pipe.text_encoder.to('cpu');torch.cuda.empty_cache()
   conditions=bank['conditions'];all_indices={r['prompt_id']:i for i,r in enumerate(bank['prompts'])};texts={pid:bank['texts'][all_indices[pid]:all_indices[pid]+1].cuda() for pid in all_indices}
   records={};targets={};originals={};gradients={};weights={};variances={};reward_separation=[];teacher_batch_check=None
   for pid in ids:
    check(60);paths=sorted((cache/'cache'/str(pid)).glob('*.pt'));assert len(paths)>=max(args.samples,args.geometry_min)
    records[pid]=[torch.load(p,map_location='cpu',weights_only=False) for p in paths]
    originals[pid]=torch.cat([r['feature'] for r in records[pid]]).double()
    variances[pid]=float((originals[pid]-originals[pid].mean(0)).square().sum(-1).mean())
    teachfile=cache/'teachers'/f'{pid}.pt';tf=[]
    if teachfile.exists():targets[pid]=torch.load(teachfile,map_location='cpu',weights_only=True)
    else:
     with torch.no_grad():
      items=teachers[pid]['teacher_images']
      for begin in range(0,len(items),args.teacher_encode_batch):
       images=[]
       for item in items[begin:begin+args.teacher_encode_batch]:
        path=Path(args.manifest).parent/item['path'];assert hashlib.sha256(path.read_bytes()).hexdigest()==item['sha256']
        images.append(image_tensor(path,512))
       image_batch=torch.cat(images).cuda();f=reward.encode_images(image_batch,checkpointing=False).detach().cpu()
       if teacher_batch_check is None and len(images)>1:
        single=reward.encode_images(image_batch[:1],checkpointing=False).detach().cpu()
        teacher_batch_check=float((single-f[:1]).abs().max());write('teacher-batch-numerics.json',{'batch_size':len(images),'single_vs_batch_feature_max_abs_error':teacher_batch_check,'tolerance':1e-4})
        if teacher_batch_check>1e-4:raise RuntimeError('Teacher batching changed features beyond numerical tolerance')
       tf.append(f);del image_batch,f
     targets[pid]=torch.cat(tf);teachfile.parent.mkdir(exist_ok=True);torch.save(targets[pid],teachfile)
    targets[pid]=targets[pid].double();nt=len(targets[pid]);ns=len(originals[pid]);anchors=torch.cat([targets[pid],originals[pid]])
    gradients[pid]=reward.gradients(anchors.float().cuda(),texts[pid].expand(len(anchors),-1)).cpu().double()
    with torch.no_grad():
     teacher_scores=reward.score(targets[pid].float().cuda(),texts[pid]).cpu()
     student_scores=reward.score(originals[pid].float().cuda(),texts[pid]).cpu()
    reward_separation.append({'prompt_id':pid,'teacher_mean':float(teacher_scores.mean()),'student_mean':float(student_scores.mean()),
       'mean_gap':float(teacher_scores.mean()-student_scores.mean()),'teacher_win_fraction':float((teacher_scores[:,None]>student_scores[None,:]).float().mean()),
       'teacher_scores':teacher_scores.tolist(),'student_scores':student_scores.tolist()})
    weights[pid]=torch.cat([torch.full((nt,),.5/nt,dtype=torch.double),torch.full((ns,),.5/ns,dtype=torch.double)])
    log({'event':'geometry_prompt','prompt_id':pid,'teacher_count':nt,'student_anchor_count':ns})
   h=sum((gradients[pid].T@(weights[pid][:,None]*gradients[pid]))/len(ids) for pid in ids)
   ev,u=torch.linalg.eigh(h);u=u[:,-64:].flip(1).contiguous();ev=ev.flip(0).clamp_min(0)
   hc=torch.stack([(gradients[pid]@u).T@(weights[pid][:,None]*(gradients[pid]@u)) for pid in ids])
   local,localroot,pool=metric_roots(hc,0);pooled,pooledroot,_=metric_roots(hc,1)
   _,shrinkroot,_=metric_roots(hc,.25)
   # Shrink within-prompt covariance, preserving average raw metric scale.
   residuals=[(f-f.mean(0))-(f-f.mean(0))@u@u.T for f in originals.values()]
   cov=sum(r.T@r/len(r) for r in residuals)/len(residuals);ce,cv=torch.linalg.eigh(cov);floor=.1*float(ce.sum())/len(ce)
   inv=(cv/(.9*ce.clamp_min(0)+floor)[None,:])@cv.T
   precision=inv*(torch.trace(cov)/torch.trace(inv@cov))
   local_ev=torch.linalg.eigvalsh(hc).clamp_min(0);pool_ev=torch.linalg.eigvalsh(pool).clamp_min(0)
   geometry={'H':h,'U':u,'Hc':hc,'local_root':localroot,'pooled_root':pooledroot,'precision':precision,'prompt_ids':ids,
       'original_features':originals,'teacher_features':targets,'variances':variances}
   save('geometry.pt',geometry)
   write('teacher-student-separation.json',reward_separation)
   write('geometry.json',{'prompts':len(ids),'rank':64,'retained_energy':float(ev[:64].sum()/ev.sum()),
      'top_local_trace_fractions':(local_ev[:,-1]/local_ev.sum(-1)).tolist(),'pooled_participation_ratio':float(pool_ev.sum()**2/pool_ev.square().sum()),
      'teacher_counts':[len(targets[p]) for p in ids],'student_geometry_counts':[len(originals[p]) for p in ids],
      'covariance_shrinkage':.1,'covariance_metric_scale':'Equal prompt weight; matched to original expected within-prompt squared distance'})
   write('protocol.json',{'config':cfg.to_dict(),'arguments':vars(args),'train_prompt_ids':ids,'source_cache':str(cache),
      'sampling':'Fixed first samples per prompt; full teacher bank; equal prompt weight; training samples also appear among original geometry anchors.',
      'gated_deployment':'Frozen original prefix; enable LoRA only on the final2 steps for gated variants or final4 for gated4 variants. Standard always-on inference is a different model.',
      'trust_bound':'Every checked prompt mean full feature drift squared <=1% of original within-prompt feature variance.',
      'heldout_evaluation':'Original development prompts excluded from this run H, Hc pooling, gradient updates, and checkpoint selection. They informed older comparisons and are not an untouched final benchmark.'})
   def get_prefix(r,pid,variant):
    if not variant.startswith('gated'):return None
    if variant.startswith('gated4'):
     if 'prefix4' not in r:
      flags=[p.requires_grad for p in params]
      try:
       with student.original():r['prefix4']=student.freeze_prefix(student.noise(r['seed']),conditions[pid].cuda(),4).cpu()
      finally:
       for p,flag in zip(params,flags):p.requires_grad_(flag)
      path=cache/'cache'/str(pid)/f"{r['sample']:03d}.pt";temporary=path.with_suffix('.pt.tmp')
      torch.save(r,temporary);temporary.replace(path)
     return r['prefix4'].cuda()
    return r['prefix'].cuda()
   def collect(pids,variant,save_label=None,ns=None):
    ns=ns or args.samples;features=[];scores=[];gated=variant.startswith('gated')
    for p in params:p.requires_grad_(False)
    try:
     for pid in pids:
      fs=[]
      rr=records.get(pid)
      if rr is None:rr=[torch.load(p,map_location='cpu',weights_only=False) for p in sorted((cache/'cache'/str(pid)).glob('*.pt'))];records[pid]=rr
      for j,r in enumerate(rr[:ns]):
       check(5);noise=student.noise(r['seed']);prefix=get_prefix(r,pid,variant)
       im=student.sample(noise,conditions[pid].cuda(),(4 if variant.startswith('gated4') else 2) if gated else 0,checkpointing=False,prefix=prefix)
       with torch.no_grad():f=reward.encode_images(im,checkpointing=False).detach();score=float(reward.score(f,texts[pid]))
       fs.append(f.cpu().double());scores.append({'prompt_id':pid,'sample':j,'seed':r['seed'],'score':score,'base_score':r['score']})
       if save_label and j<2:
        path=out/'images'/save_label/f'{pid}-{j}.png';path.parent.mkdir(parents=True,exist_ok=True)
        Image.fromarray((im[0].detach().cpu().permute(1,2,0).numpy()*255).round().astype('uint8')).save(path)
       del im,f
      assert len(fs)==ns,('Incomplete student bank',pid,len(fs),ns)
      features.append(torch.cat(fs))
    finally:
     for p in params:p.requires_grad_(True)
    return features,scores
   def objective(fs,pids,roots,variant):
    return loss_and_cotangents(fs,[originals[p][:len(f)] for p,f in zip(pids,fs)],[targets[p] for p in pids],u,
          roots[[ids.index(p) for p in pids]],preservation_precision=precision if 'cov' in variant else None)
   last_replay_halves={};last_gradient_agreement={}
   def replay(fs,cots,pids,variant):
    total=torch.zeros(sum(p.numel() for p in params));rows=[];gated=variant.startswith('gated');horizon=10 if variant=='shared_full' else (4 if variant.startswith('gated4') else 2)
    halves=[torch.zeros_like(total),torch.zeros_like(total)] if all(len(f)==32 for f in fs) else None
    prompt_sums=[];sample_halves=[torch.zeros_like(total),torch.zeros_like(total)]
    for i,pid in enumerate(pids):
     prompt_sum=torch.zeros_like(total)
     for j,r in enumerate(records[pid][:len(fs[i])]):
      check(20);im=student.sample(student.noise(r['seed']),conditions[pid].cuda(),horizon,checkpointing=True,prefix=get_prefix(r,pid,variant))
      feature=reward.encode_images(im,checkpointing=True);error=float((feature.detach().cpu().double()-fs[i][j:j+1]).abs().max())
      if error>1e-6:raise RuntimeError(f'Feature replay changed: {error}')
      gg=torch.autograd.grad(feature,params,grad_outputs=cots[i][j:j+1].float().cuda(),allow_unused=True);g=flat(gg,params)
      if not torch.isfinite(g).all():raise FloatingPointError('Nonfinite parameter gradient')
      total+=g
      prompt_sum+=g;sample_halves[int(j>=len(fs[i])//2)]+=g
      if halves is not None:halves[j//16]+=g
      rows.append({'prompt_id':pid,'sample':j,'norm':float(g.double().norm()),'replay_error':error});del im,feature,gg,g
     prompt_sums.append(prompt_sum)
     log({'event':'gradient_prompt','variant':variant,'prompt_id':pid,'images':len(fs[i]),'aggregate_norm':float(total.double().norm())})
    pg=torch.stack(prompt_sums).double();gram=pg@pg.T;pn=gram.diag().clamp_min(0).sqrt()
    pc=gram/(pn[:,None]*pn[None,:]).clamp_min(1e-30)
    sa,sb=[x.double() for x in sample_halves]
    last_gradient_agreement.clear();last_gradient_agreement.update({
        'prompt_ids':pids,'prompt_gradient_norms':pn.tolist(),'prompt_gradient_cosines':pc.tolist(),
        'aggregate_to_sum_prompt_norm_ratio':float(total.double().norm()/pn.sum().clamp_min(1e-30)),
        'within_prompt_sample_halves_cosine':float(torch.nn.functional.cosine_similarity(sa,sb,dim=0)),
        'within_prompt_sample_half_norms':[float(sa.norm()),float(sb.norm())],
        'scope':'Per-prompt gradient sums and disjoint image halves conditional on the same empirical OT couplings. These are gradient disagreement diagnostics, not independent estimates of population variance.'})
    last_replay_halves.clear()
    if halves is not None:
     a,b=[h.double() for h in halves]
     last_replay_halves.update({'cosine':float(torch.nn.functional.cosine_similarity(a,b,dim=0)),
          'first_half_norm':float(a.norm()),'second_half_norm':float(b.norm()),
          'relative_half_difference':float((a-b).norm()/(a+b).norm()),
          'scope':'Disjoint16-image halves per prompt; both use cotangents from the same32-image empirical OT problem, so this isolates VJP sampling variation conditional on those cotangents.'})
    return total,rows
   summary=[]
   guard_ids=ids[::max(1,len(ids)//args.guard_prompts)][:args.guard_prompts] if args.guard_prompts else []
   for variant in args.variants.split(','):
    variant_cfg=cfg.to_dict();variant_cfg['gradient_steps']=10 if variant=='shared_full' else (4 if variant.startswith('gated4') else 2)
    with torch.no_grad():
     for p,p0 in zip(params,bank['initial_parameters']):p.copy_(p0)
    roots=shrinkroot if 'shrink' in variant else (pooledroot if 'pooled' in variant else localroot)
    identity=fingerprint({'variant':variant,'prompt_ids':ids,'samples':args.samples,'batch_prompts':args.batch_prompts,
        'student_model':cfg.student_model,'student_revision':cfg.student_revision,'student_resolution':512,'student_steps':10,
        'guidance':cfg.student_guidance,'lora_rank':cfg.lora_rank,'precision':cfg.precision,'preservation_weight':.01,
        'cost_normalization':64,'sinkhorn_epsilon':.05,'parameter_names':bank['parameter_names']},
        [u,roots]+([precision] if 'cov' in variant else [])+[originals[p] for p in ids]+[targets[p] for p in ids])
    opt=torch.optim.AdamW(params,lr=args.learning_rate,weight_decay=0);accepted=0;history=[];start_step=0
    if args.resume_checkpoint:
     start_step,accepted,history=restore_checkpoint(args.resume_checkpoint,identity,variant,params,opt)
     if args.resume_learning_rate is not None:
      for group in opt.param_groups:group['lr']=args.resume_learning_rate
     write('resume.json',{'checkpoint':args.resume_checkpoint,'start_step':start_step,'objective_fingerprint':identity,
         'learning_rate_override':args.resume_learning_rate});log({'event':'resumed','start_step':start_step,'accepted':accepted})
    # Same predetermined prompt order in every variant. Pilot repeat uses fixed
    # banks; broader fit covers all selected prompts once per requested epoch.
    batches=[ids[i:i+args.batch_prompts] for i in range(0,len(ids),args.batch_prompts)]*args.epochs*args.pilot_repeat
    if args.max_steps:batches=batches[:args.max_steps]
    if start_step>len(batches):raise ValueError('Resume checkpoint is beyond requested update count')
    for step in range(start_step,len(batches)):
     pids=batches[step]
     check(120);tick=time.monotonic()
     if step==0:fs=[originals[p][:args.samples].clone() for p in pids]
     else:fs,_=collect(pids,variant)
     before,cots=objective(fs,pids,roots,variant);gradient,grows=replay(fs,cots,pids,variant)
     gradient_agreement=dict(last_gradient_agreement)
     if step==0:
      save(f'{variant}/initial-gradient.pt',{'gradient':gradient,'image_gradient_stats':grows})
     if args.compare_sample_counts and step==0 and variant==args.variants.split(',')[0]:
      assert args.samples==16 and all(len(originals[p])>=32 for p in pids)
      full_features=[originals[p][:32].clone() for p in pids];full_metrics,full_cots=objective(full_features,pids,roots,variant)
      full_gradient,full_rows=replay(full_features,full_cots,pids,variant)
      comparison={'student_samples':[16,32],'prompt_ids':pids,'teacher_counts':[len(targets[p]) for p in pids],
         'feature_objective_16':before,'feature_objective_32':full_metrics,
         'parameter_gradient_cosine':float(torch.nn.functional.cosine_similarity(gradient.double(),full_gradient.double(),dim=0)),
         'parameter_gradient_norm_16':float(gradient.double().norm()),'parameter_gradient_norm_32':float(full_gradient.double().norm()),
         'relative_parameter_gradient_difference':float((gradient-full_gradient).double().norm()/full_gradient.double().norm()),
         'full32_disjoint_half_gradients':dict(last_replay_halves),
         'scope':'Paired initial-state comparison using same prompts, geometry, and full teacher banks. The32-student bank contains the16-student bank.'}
      write('sample-count-gradient-comparison.json',comparison);save('sample-count32-gradient.pt',{'gradient':full_gradient,'image_gradient_stats':full_rows});log({'event':'sample_count_comparison',**comparison})
     if args.check_gradient and step==0 and variant==args.variants.split(',')[0]:
      base_params=[p.detach().clone() for p in params];direction=gradient/gradient.double().norm()
      pieces=[x.reshape(p.shape).to(p) for x,p in zip(direction.split([p.numel() for p in params]),params)];fd=[]
      try:
       for radius in [1e-3,3e-4]:
        values=[];actual=[]
        for sign in [-1,1]:
         with torch.no_grad():
          for p,p0,d in zip(params,base_params,pieces):p.copy_(p0+sign*radius*d)
          actual.append(flat([p-p0 for p,p0 in zip(params,base_params)],params))
         candidate,_=collect(pids,variant);values.append(objective(candidate,pids,roots,variant)[0]['total'])
        prediction=float(gradient.double()@(actual[1]-actual[0]).double());observed=values[1]-values[0]
        fd.append({'radius':radius,'predicted_difference':prediction,'observed_difference':observed,'relative_error':abs(prediction-observed)/abs(prediction)})
        log({'event':'objective_finite_difference','variant':variant,**fd[-1]})
      finally:
       with torch.no_grad():
        for p,p0 in zip(params,base_params):p.copy_(p0)
      write('objective-finite-differences.json',fd)
      if min(r['relative_error'] for r in fd)>.05:raise RuntimeError('No directional finite-difference check within5%; investigate before training')
     initial,proposed,delta,norm=propose(params,opt,gradient)
     delta,proposal_kind=ensure_descent(params,initial,proposed,delta,gradient);flatdelta=flat(delta,params)
     prediction=float(gradient.double()@flatdelta.double());trials=[];chosen=None;after=None;accepted_features=None;accepted_guards=None;accepted_scores=None
     for scale in [1.,.25,.0625,.015625,.00390625]:
      check(30);set_candidate(params,initial,delta,scale);candidate,score_rows=collect(pids,variant)
      values,_=objective(candidate,pids,roots,variant)
      ratios=[row['feature_drift_squared']/variances[pid] for row,pid in zip(values['per_prompt'],pids)]
      max_individual=max(float(((f-originals[pid][:len(f)]).square().sum(-1)/variances[pid]).max()) for pid,f in zip(pids,candidate))
      extra_guards=[pid for pid in guard_ids if pid not in pids];guard_ratios=[];guard_features=[]
      if extra_guards:
       guard_features,_=collect(extra_guards,variant,ns=args.guard_samples)
       guard_ratios=[float((f-originals[pid][:len(f)]).square().sum(-1).mean())/variances[pid] for pid,f in zip(extra_guards,guard_features)]
      decrease=before['total']-values['total'];required=max(1e-7,-1e-4*scale*prediction)
      ok=decrease>=required and max(ratios+guard_ratios)<=.01 and max_individual<=.05 and math.isfinite(values['total'])
      trial={'scale':scale,'objective':values,'mean_score_change':sum(r['score']-r['base_score'] for r in score_rows)/len(score_rows),
         'max_normalized_drift':max(ratios),'max_individual_normalized_drift':max_individual,'guard_prompt_ids':extra_guards,'max_guard_normalized_drift':max(guard_ratios,default=0.),'passed':ok,'required_decrease':required}
      trials.append(trial);log({'event':'candidate','variant':variant,'step':step,**trial})
      if ok:
       chosen=scale;after=values;accepted_features=candidate;accepted_guards={'prompt_ids':extra_guards,'features':guard_features};accepted_scores=score_rows;break
     finish_candidate(params,opt,initial,proposed,delta,chosen)
     if chosen is not None:accepted+=1
     # Adapt next proposal size to successful scale. Do not repeatedly pay for
     # the same oversized candidate, or advance Adam after rejecting a step.
     current_lr=opt.param_groups[0]['lr'];next_lr=current_lr*(chosen if chosen is not None else .00390625)
     if chosen==1. and step>0 and history[-1]['accepted_scale']==1.:next_lr=min(args.learning_rate,next_lr*1.25)
     for group in opt.param_groups:group['lr']=max(next_lr,1e-9)
     row={'step':step,'prompt_ids':pids,'before':before,'after':after,'trials':trials,'accepted_scale':chosen,
       'gradient_norm':norm,'proposal_kind':proposal_kind,'parameter_delta_norm':float(flatdelta.double().norm()),'linear_prediction_full_scale':prediction,
       'learning_rate':current_lr,'next_learning_rate':next_lr,'seconds':time.monotonic()-tick,'gradient_images':grows,
       'gradient_agreement':gradient_agreement}
     history.append(row);write(f'{variant}/history.json',history)
     save(f'{variant}/features/step-{step+1:04d}.pt',{'prompt_ids':pids,'before':fs,'after':accepted_features,
         'guards':accepted_guards,'scores_after':accepted_scores,'accepted_scale':chosen,'step':step})
     state={'parameters':[p.detach().cpu() for p in params],'optimizer':opt.state_dict(),'variant':variant,'step':step,
         'accepted':accepted,'config':variant_cfg,'objective_fingerprint':identity}
     save(f'{variant}/checkpoint.pt',state)
     if (step+1)%8==0:
      save(f'{variant}/checkpoint-{step+1:04d}.pt',state)
     if step==0:
      save(f'{variant}/first-checkpoint.pt',state)
     if args.compare_always_on_first_step and step==0 and chosen is not None and variant.startswith('gated'):
      # At zero-output initialization, the shared-adapter truncated2 gradient
      # equals the gated2 gradient. Evaluate that EXACT same accepted update
      # with adapters also enabled in the early steps, without changing weights.
      always,scores=collect(pids,'shared_tail',save_label=variant+'-always-on-counterfactual')
      counter,_=objective(always,pids,roots,variant)
      write(f'{variant}/always-on-first-update.json',{'before':before,'gated_after':after,'always_on_after':counter,
          'always_on_mean_score_gain':sum(r['score']-r['base_score'] for r in scores)/len(scores),
          'scope':'Same weights/update, different inference activation times. For gated2, first-step gradient also matches shared-adapter truncated2 at zero-output initialization. Not a full10-gradient training comparison.'})
     log({'event':'step_done','variant':variant,'step':step,'accepted_scale':chosen,'seconds':row['seconds']})
    write(f'{variant}/summary.json',{'accepted':accepted,'attempted':len(history),'geometry_prompts':len(ids),
       'trained_prompts':len({p for row in history for p in row['prompt_ids']}),'student_samples_per_prompt':args.samples,
       'differentiated_images':sum(len(row['gradient_images']) for row in history)})
    summary.append({'variant':variant,'accepted':accepted,'attempted':len(history)})
    from diffusers.utils import convert_state_dict_to_diffusers
    from peft import get_peft_model_state_dict
    adapter=out/variant/'adapter';adapter.mkdir(parents=True,exist_ok=True)
    student.pipe.save_lora_weights(str(adapter),unet_lora_layers=convert_state_dict_to_diffusers(get_peft_model_state_dict(student.pipe.unet)),safe_serialization=True)
    write(f'{variant}/adapter/inference-policy.json',{'student_steps':10,'student_resolution':512,'cfg':7.5,'scheduler':'DDIM eta0','adapter_active_steps':list(range(6,10)) if variant.startswith('gated4') else ([8,9] if variant.startswith('gated') else list(range(10))),
       'warning':'For gated adapters, enable LoRA only at adapter_active_steps. Always-on stock adapter inference is not the trained model.'})
    if args.evaluate_heldout:
     testids=[r['prompt_id'] for r in bank['prompts'] if r['split']=='heldout'];features,scores=collect(testids,variant,save_label=variant,ns=4)
     save(f'{variant}/heldout-features.pt',dict(zip(testids,features)));write(f'{variant}/heldout-scores.json',scores)
   write('complete.json',{'variants':summary,'seconds':time.monotonic()-start})
 except BaseException:
  write('failure.json',{'traceback':traceback.format_exc(),'seconds':time.monotonic()-start});raise
if __name__=='__main__':main()
