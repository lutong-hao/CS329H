"""Persist exact original prefixes/features for final-two-step gated LoRA.
Teacher images are cached public images; this program generates SD1.5 only.
"""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import json,time,traceback,argparse
from pathlib import Path
import torch
from PIL import Image
from .runtime.config import Config
from .runtime.models import StudentSampler,PickScoreFeatures
from .runtime.numerics import strict_numerics
from .tensor_utils import stable_seed
OUT=None
def save(name,value):
 p=OUT/name;p.parent.mkdir(exist_ok=True,parents=True);q=p.with_suffix(p.suffix+'.tmp');torch.save(value,q);q.replace(p)
def log(row):
 print(json.dumps(row),flush=True)
 with (OUT/'cache-progress.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
def main():
 global OUT
 ap=argparse.ArgumentParser();ap.add_argument('--expanded-prompts',type=int,default=32)
 ap.add_argument('--output',default='output/spot512/collected/spot512')
 ap.add_argument('--selection',required=True,help='JSON object with the predeclared prompts and train/heldout splits')
 ap.add_argument('--config',required=True,help='Pinned model configuration JSON')
 ap.add_argument('--prefix-batch',type=int,choices=[1,2,4],default=1)
 ap.add_argument('--phase',choices=['all','train16','heldout4','geometry64'],default='all');args=ap.parse_args()
 OUT=Path(args.output);OUT.mkdir(parents=True,exist_ok=True)
 cfg=Config(**json.loads(Path(args.config).read_text()))
 cfg.student_resolution=512;cfg.student_steps=10;cfg.gradient_steps=2;cfg.precision='fp32';cfg.strict_numerics=True;cfg.activation_checkpointing=True
 torch.manual_seed(329);torch.set_num_threads(4)
 selected=json.loads(Path(args.selection).read_text());prompts=selected['prompts']
 with strict_numerics(True):
  torch.use_deterministic_algorithms(True,warn_only=False)
  student=StudentSampler(cfg,trainable=True);reward=PickScoreFeatures(cfg)
  save('reward-head.pt',{'visual_projection':reward.model.visual_projection.weight.detach().cpu(),'logit_scale':reward.model.logit_scale.detach().cpu()})
  conditions={r['prompt_id']:student.conditioning(r['prompt']).cpu() for r in prompts}
  texts=reward.encode_text([r['prompt'] for r in prompts]).cpu()
  conditioning_bank={'conditions':conditions,'texts':texts,'prompts':prompts,'config':cfg.to_dict(),
       'initial_parameters':[p.detach().cpu() for p in student.parameters()],
       'parameter_names':[n for n,p in student.pipe.unet.named_parameters() if p.requires_grad]}
  if (OUT/'conditioning.pt').exists():
   previous=torch.load(OUT/'conditioning.pt',map_location='cpu',weights_only=False)
   assert previous['parameter_names']==conditioning_bank['parameter_names']
   assert all(torch.equal(a,b) for a,b in zip(previous['initial_parameters'],conditioning_bank['initial_parameters'])),'Adapter initialization changed on cache resume'
   assert torch.equal(previous['texts'],texts) and all(torch.equal(previous['conditions'][p],conditions[p]) for p in conditions),'Prompt conditioning changed on cache resume'
  save('conditioning.pt',conditioning_bank)
  for p in student.parameters():p.requires_grad_(False)
  student.pipe.text_encoder.to('cpu');torch.cuda.empty_cache();started=time.monotonic()
  # First build16 samples for every train prompt, so broad training can begin
  # with complete coverage before expanding each prompt to64 geometry anchors.
  jobs=[]
  expanded=set(r['prompt_id'] for r in [x for x in prompts if x['split']=='train'][:args.expanded_prompts])
  for phase in ['train16','heldout4','geometry64']:
   if args.phase!='all' and phase!=args.phase:continue
   for r in prompts:
    train=r['split']=='train'
    if phase=='train16' and train:indices=range(16)
    elif phase=='heldout4' and not train:indices=range(4)
    elif phase=='geometry64' and train and r['prompt_id'] in expanded:indices=range(16,max(32,64-r['teacher_count']))
    else:continue
    jobs.extend((phase,r,j) for j in indices)
  prefetched={}
  for number,(phase,r,j) in enumerate(jobs):
   pid=r['prompt_id'];path=f'cache/{pid}/{j:03d}.pt'
   if (OUT/path).exists():continue
   seed=stable_seed(20261204,'spot512-original',str(pid),j);noise=student.noise(seed);condition=conditions[pid].cuda()
   with torch.no_grad():
    if number not in prefetched:
     batch=[]
     for ni in range(number,min(len(jobs),number+args.prefix_batch)):
      phase2,r2,j2=jobs[ni]
      if phase2!=phase or r2['prompt_id']!=pid:break
      if not (OUT/f'cache/{pid}/{j2:03d}.pt').exists():batch.append((ni,stable_seed(20261204,'spot512-original',str(pid),j2)))
     size=len(batch);assert size
     noises=torch.cat([student.noise(seed2) for _,seed2 in batch])
     batch_condition=torch.cat([condition[:1].repeat(size,1,1),condition[1:].repeat(size,1,1)])
     torch.cuda.synchronize();prefix_start=time.monotonic()
     batch4=student.freeze_prefix(noises,batch_condition,4);batch2=batch4.clone()
     for timestep in student.scheduler.timesteps[-4:-2]:
      eps=student._predict(batch2,batch_condition,timestep)
      batch2=student.scheduler.step(eps,timestep,batch2,eta=0.,return_dict=False)[0]
     torch.cuda.synchronize();prefix_seconds=(time.monotonic()-prefix_start)/size
     for k,(ni,_) in enumerate(batch):prefetched[ni]=(batch4[k:k+1].cpu().clone(),batch2[k:k+1].cpu().clone(),prefix_seconds,[s for _,s in batch])
     del noises,batch_condition,batch4,batch2,eps
    p4,p2,prefix_seconds,batch_seeds=prefetched.pop(number);prefix4=p4.cuda();prefix=p2.cuda();tick=time.monotonic()
    # Both LoRA matrices initially have exactly zero effective product. The
    # prefix is hence the original student; later updates reuse it unchanged.
    image=student.sample(noise,condition,2,checkpointing=False,prefix=prefix)
    feature=reward.encode_images(image,checkpointing=False).detach()
    score=float(reward.score(feature,texts[[prompts.index(r)]].cuda()))
   save(path,{'prompt_id':pid,'sample':j,'seed':seed,'prefix':prefix.cpu(),'prefix4':prefix4.cpu(),'feature':feature.cpu(),'score':score,
       'prefix_batch_size':len(batch_seeds),'prefix_batch_seeds':batch_seeds})
   if j<2:
    dest=OUT/'images'/'base'/f'{pid}-{j}.png';dest.parent.mkdir(parents=True,exist_ok=True)
    Image.fromarray((image[0].cpu().permute(1,2,0).numpy()*255).round().astype('uint8')).save(dest)
   if j%8==7 or j==3:log({'phase':phase,'prompt_id':pid,'sample':j,'completed':number+1,'expected':len(jobs),'seconds':time.monotonic()-started,'image_seconds':time.monotonic()-tick+prefix_seconds,'prefix_batch_size':len(batch_seeds)})
   del image,feature,prefix
  complete_name='cache.complete.json' if args.phase=='all' else f'cache.{args.phase}-{args.expanded_prompts}.complete.json'
  (OUT/complete_name).write_text(json.dumps({'images':len(jobs),'seconds':time.monotonic()-started,'expanded_prompts':args.expanded_prompts,
      'purpose':'Paired16-versus32+ student-anchor stability check on32 prompts; all128 have16 student anchors and their full teacher banks.'}))
if __name__=='__main__':
 try:main()
 except BaseException:
  if OUT is not None:(OUT/'cache.failure.txt').write_text(traceback.format_exc())
  raise
