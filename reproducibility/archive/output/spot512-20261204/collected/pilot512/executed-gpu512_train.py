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
from distillation.config import Config
from distillation.models import StudentSampler,PickScoreFeatures
from distillation.numerics import strict_numerics
from distillation.image_preprocessing import image_tensor
from gpu_ot_comparison import flat
from spot_controls import loss_and_cotangents,metric_roots,propose,set_candidate,finish_candidate

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--output',required=True);ap.add_argument('--manifest',default='/opt/cs329h/spot-data/teacher-manifest.json')
 ap.add_argument('--cache',default='/opt/cs329h/results/spot512');ap.add_argument('--prompts',type=int,default=4)
 ap.add_argument('--samples',type=int,default=16);ap.add_argument('--batch-prompts',type=int,default=4);ap.add_argument('--epochs',type=int,default=1)
 ap.add_argument('--variants',default='gated_local,gated_pooled');ap.add_argument('--learning-rate',type=float,default=1e-4)
 ap.add_argument('--max-seconds',type=float,default=3000);ap.add_argument('--geometry-min',type=int,default=16)
 ap.add_argument('--evaluate-heldout',action='store_true');ap.add_argument('--pilot-repeat',type=int,default=1)
 args=ap.parse_args();out=Path(args.output);out.mkdir(parents=True,exist_ok=True);cache=Path(args.cache);start=time.monotonic()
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
 cfg=Config(**bank['config']);cfg.gradient_steps=2;cfg.student_resolution=512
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
   with torch.no_grad():
    for p,p0 in zip(params,bank['initial_parameters']):p.copy_(p0)
   student.pipe.text_encoder.to('cpu');torch.cuda.empty_cache()
   conditions=bank['conditions'];all_indices={r['prompt_id']:i for i,r in enumerate(bank['prompts'])};texts={pid:bank['texts'][all_indices[pid]:all_indices[pid]+1].cuda() for pid in all_indices}
   records={};targets={};originals={};gradients={};weights={};variances={}
   for pid in ids:
    check(60);paths=sorted((cache/'cache'/str(pid)).glob('*.pt'));assert len(paths)>=max(args.samples,args.geometry_min)
    records[pid]=[torch.load(p,map_location='cpu',weights_only=False) for p in paths]
    originals[pid]=torch.cat([r['feature'] for r in records[pid]]).double()
    variances[pid]=float((originals[pid]-originals[pid].mean(0)).square().sum(-1).mean())
    teachfile=cache/'teachers'/f'{pid}.pt';tf=[]
    if teachfile.exists():targets[pid]=torch.load(teachfile,map_location='cpu',weights_only=True)
    else:
     with torch.no_grad():
      for item in teachers[pid]['teacher_images']:
       path=Path(args.manifest).parent/item['path'];assert hashlib.sha256(path.read_bytes()).hexdigest()==item['sha256']
       f=reward.encode_images(image_tensor(path,512).cuda(),checkpointing=False).detach().cpu();tf.append(f)
     targets[pid]=torch.cat(tf);teachfile.parent.mkdir(exist_ok=True);torch.save(targets[pid],teachfile)
    targets[pid]=targets[pid].double();nt=len(targets[pid]);ns=len(originals[pid]);anchors=torch.cat([targets[pid],originals[pid]])
    gradients[pid]=reward.gradients(anchors.float().cuda(),texts[pid].expand(len(anchors),-1)).cpu().double()
    weights[pid]=torch.cat([torch.full((nt,),.5/nt,dtype=torch.double),torch.full((ns,),.5/ns,dtype=torch.double)])
    log({'event':'geometry_prompt','prompt_id':pid,'teacher_count':nt,'student_anchor_count':ns})
   h=sum((gradients[pid].T@(weights[pid][:,None]*gradients[pid]))/len(ids) for pid in ids)
   ev,u=torch.linalg.eigh(h);u=u[:,-64:].flip(1).contiguous();ev=ev.flip(0).clamp_min(0)
   hc=torch.stack([(gradients[pid]@u).T@(weights[pid][:,None]*(gradients[pid]@u)) for pid in ids])
   local,localroot,pool=metric_roots(hc,0);pooled,pooledroot,_=metric_roots(hc,1)
   # Shrink within-prompt covariance, preserving average raw metric scale.
   residuals=torch.cat([(f-f.mean(0))-(f-f.mean(0))@u@u.T for f in originals.values()])
   cov=residuals.T@residuals/len(residuals);ce,cv=torch.linalg.eigh(cov);floor=.1*float(ce.sum())/len(ce)
   inv=(cv/(.9*ce.clamp_min(0)+floor)[None,:])@cv.T
   precision=inv*(torch.trace(cov)/torch.trace(inv@cov))
   local_ev=torch.linalg.eigvalsh(hc).clamp_min(0);pool_ev=torch.linalg.eigvalsh(pool).clamp_min(0)
   geometry={'H':h,'U':u,'Hc':hc,'local_root':localroot,'pooled_root':pooledroot,'precision':precision,'prompt_ids':ids,
       'original_features':originals,'teacher_features':targets,'variances':variances}
   save('geometry.pt',geometry)
   write('geometry.json',{'prompts':len(ids),'rank':64,'retained_energy':float(ev[:64].sum()/ev.sum()),
      'top_local_trace_fractions':(local_ev[:,-1]/local_ev.sum(-1)).tolist(),'pooled_participation_ratio':float(pool_ev.sum()**2/pool_ev.square().sum()),
      'teacher_counts':[len(targets[p]) for p in ids],'student_geometry_counts':[len(originals[p]) for p in ids],
      'covariance_shrinkage':.1,'covariance_metric_scale':'Matched to original expected within-prompt squared distance'})
   write('protocol.json',{'config':cfg.to_dict(),'arguments':vars(args),'train_prompt_ids':ids,'source_cache':str(cache),
      'sampling':'Fixed first samples per prompt; full teacher bank; equal prompt weight; training samples also appear among original geometry anchors.',
      'gated_deployment':'Disable LoRA during first8 DDIM steps, enable only final2. Standard always-on adapter inference is a different model.',
      'trust_bound':'Every checked prompt mean full feature drift squared <=1% of original within-prompt feature variance.',
      'final_test':'Original heldout prompts excluded from H, Hc pooling, gradient updates, and model selection.'})
   def collect(pids,variant,save_label=None,ns=None):
    ns=ns or args.samples;features=[];scores=[];gated=variant.startswith('gated')
    for p in params:p.requires_grad_(False)
    try:
     for pid in pids:
      fs=[]
      rr=records.get(pid)
      if rr is None:rr=[torch.load(p,map_location='cpu',weights_only=False) for p in sorted((cache/'cache'/str(pid)).glob('*.pt'))];records[pid]=rr
      for j,r in enumerate(rr[:ns]):
       check(5);noise=student.noise(r['seed']);prefix=r['prefix'].cuda() if gated else None
       im=student.sample(noise,conditions[pid].cuda(),2 if gated else 0,checkpointing=False,prefix=prefix)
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
   def replay(fs,cots,pids,variant):
    total=torch.zeros(sum(p.numel() for p in params));rows=[];gated=variant.startswith('gated');horizon=10 if variant=='shared_full' else 2
    for i,pid in enumerate(pids):
     for j,r in enumerate(records[pid][:args.samples]):
      check(20);im=student.sample(student.noise(r['seed']),conditions[pid].cuda(),horizon,checkpointing=True,prefix=r['prefix'].cuda() if gated else None)
      feature=reward.encode_images(im,checkpointing=True);error=float((feature.detach().cpu().double()-fs[i][j:j+1]).abs().max())
      if error>1e-6:raise RuntimeError(f'Feature replay changed: {error}')
      gg=torch.autograd.grad(feature,params,grad_outputs=cots[i][j:j+1].float().cuda(),allow_unused=True);g=flat(gg,params)
      if not torch.isfinite(g).all():raise FloatingPointError('Nonfinite parameter gradient')
      total+=g;rows.append({'prompt_id':pid,'sample':j,'norm':float(g.double().norm()),'replay_error':error});del im,feature,gg,g
     log({'event':'gradient_prompt','variant':variant,'prompt_id':pid,'images':args.samples,'aggregate_norm':float(total.double().norm())})
    return total,rows
   summary=[]
   for variant in args.variants.split(','):
    with torch.no_grad():
     for p,p0 in zip(params,bank['initial_parameters']):p.copy_(p0)
    roots=pooledroot if 'pooled' in variant else localroot
    opt=torch.optim.AdamW(params,lr=args.learning_rate,weight_decay=0);accepted=0;history=[]
    # Same predetermined prompt order in every variant. Pilot repeat uses fixed
    # banks; broader fit covers all selected prompts once per requested epoch.
    batches=[ids[i:i+args.batch_prompts] for i in range(0,len(ids),args.batch_prompts)]*args.epochs*args.pilot_repeat
    for step,pids in enumerate(batches):
     check(120);tick=time.monotonic()
     if step==0:fs=[originals[p][:args.samples].clone() for p in pids]
     else:fs,_=collect(pids,variant)
     before,cots=objective(fs,pids,roots,variant);gradient,grows=replay(fs,cots,pids,variant)
     initial,proposed,delta,norm=propose(params,opt,gradient);flatdelta=flat(delta,params)
     prediction=float(gradient.double()@flatdelta.double());trials=[];chosen=None;after=None
     for scale in [1.,.25,.0625,.015625,.00390625]:
      check(30);set_candidate(params,initial,delta,scale);candidate,score_rows=collect(pids,variant)
      values,_=objective(candidate,pids,roots,variant)
      ratios=[row['feature_drift_squared']/variances[pid] for row,pid in zip(values['per_prompt'],pids)]
      decrease=before['total']-values['total'];required=max(1e-7,-1e-4*scale*prediction)
      ok=decrease>=required and max(ratios)<=.01 and math.isfinite(values['total'])
      trial={'scale':scale,'objective':values,'mean_score_change':sum(r['score']-r['base_score'] for r in score_rows)/len(score_rows),
         'max_normalized_drift':max(ratios),'passed':ok,'required_decrease':required}
      trials.append(trial);log({'event':'candidate','variant':variant,'step':step,**trial})
      if ok:chosen=scale;after=values;break
     finish_candidate(params,opt,initial,proposed,delta,chosen)
     if chosen is not None:accepted+=1
     # Adapt next proposal size to successful scale. Do not repeatedly pay for
     # the same oversized candidate, or advance Adam after rejecting a step.
     current_lr=opt.param_groups[0]['lr'];next_lr=current_lr*(chosen if chosen is not None else .00390625)
     for group in opt.param_groups:group['lr']=max(next_lr,1e-9)
     row={'step':step,'prompt_ids':pids,'before':before,'after':after,'trials':trials,'accepted_scale':chosen,
       'gradient_norm':norm,'adam_delta_norm':float(flatdelta.double().norm()),'linear_prediction_full_scale':prediction,
       'learning_rate':current_lr,'next_learning_rate':next_lr,'seconds':time.monotonic()-tick,'gradient_images':grows}
     history.append(row);write(f'{variant}/history.json',history)
     save(f'{variant}/checkpoint.pt',{'parameters':[p.detach().cpu() for p in params],'optimizer':opt.state_dict(),'variant':variant,'step':step,'accepted':accepted,'config':cfg.to_dict()})
     log({'event':'step_done','variant':variant,'step':step,'accepted_scale':chosen,'seconds':row['seconds']})
    write(f'{variant}/summary.json',{'accepted':accepted,'attempted':len(history),'trained_prompts':len(ids),'student_samples_per_prompt':args.samples})
    summary.append({'variant':variant,'accepted':accepted,'attempted':len(history)})
    if args.evaluate_heldout:
     testids=[r['prompt_id'] for r in bank['prompts'] if r['split']=='heldout'];features,scores=collect(testids,variant,save_label=variant,ns=4)
     save(f'{variant}/heldout-features.pt',dict(zip(testids,features)));write(f'{variant}/heldout-scores.json',scores)
   write('complete.json',{'variants':summary,'seconds':time.monotonic()-start})
 except BaseException:
  write('failure.json',{'traceback':traceback.format_exc(),'seconds':time.monotonic()-start});raise
if __name__=='__main__':main()
