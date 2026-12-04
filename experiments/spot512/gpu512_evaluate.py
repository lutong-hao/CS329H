"""Paired evaluation on original held-out prompts; no optimization or selection."""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import argparse,json,time,traceback
from pathlib import Path
import torch
from PIL import Image
from .runtime.models import StudentSampler,PickScoreFeatures
from .runtime.config import Config
from .runtime.numerics import strict_numerics
from .tensor_utils import validate_cache_config
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--checkpoints',required=True,help='JSON list of label,path,active_steps')
 ap.add_argument('--output',required=True);ap.add_argument('--cache',default='output/spot512/collected/spot512')
 ap.add_argument('--split',choices=['train','heldout'],default='heldout');ap.add_argument('--offset',type=int,default=0)
 ap.add_argument('--samples',type=int,default=4);ap.add_argument('--limit-prompts',type=int,default=0);ap.add_argument('--max-seconds',type=float,default=1800)
 args=ap.parse_args();cache=Path(args.cache);out=Path(args.output);out.mkdir(parents=True,exist_ok=True);start=time.monotonic()
 bank=torch.load(cache/'conditioning.pt',map_location='cpu',weights_only=False);cfg=Config(**bank['config'])
 validate_cache_config(cfg)
 jobs=json.loads(Path(args.checkpoints).read_text());selected=[r for r in bank['prompts'] if r['split']==args.split]
 if args.limit_prompts:selected=selected[:args.limit_prompts]
 selected=[r for r in selected if (cache/'cache'/str(r['prompt_id'])/f'{args.offset+args.samples-1:03d}.pt').exists()]
 if not selected:raise RuntimeError('No complete requested evaluation banks')
 if args.split=='heldout' and not args.limit_prompts:assert len(selected)==96,'Missing final held-out prompts'
 def write(name,x):
  p=out/name;p.parent.mkdir(parents=True,exist_ok=True);q=p.with_suffix(p.suffix+'.tmp');q.write_text(json.dumps(x,indent=2,allow_nan=False));q.replace(p)
 torch.set_num_threads(4);torch.manual_seed(329)
 try:
  with strict_numerics(True):
   torch.use_deterministic_algorithms(True,warn_only=False)
   student=StudentSampler(cfg,trainable=True);reward=PickScoreFeatures(cfg);params=student.parameters()
   names=[n for n,p in student.pipe.unet.named_parameters() if p.requires_grad]
   assert names==bank['parameter_names'];student.pipe.text_encoder.to('cpu');torch.cuda.empty_cache()
   for p in params:p.requires_grad_(False)
   indexes={r['prompt_id']:i for i,r in enumerate(bank['prompts'])}
   for job in jobs:
    checkpoint=torch.load(job['path'],map_location='cpu',weights_only=False)
    with torch.no_grad():
     for p,q in zip(params,checkpoint['parameters']):
      assert p.shape==q.shape;p.copy_(q)
    assert len(params)==len(checkpoint['parameters']);records=[];features={}
    for i,prompt in enumerate(selected):
     pid=prompt['prompt_id'];fs=[]
     for j in range(args.offset,args.offset+args.samples):
      if time.monotonic()-start>args.max_seconds:raise TimeoutError('Bounded evaluation time exceeded')
      r=torch.load(cache/'cache'/str(pid)/f'{j:03d}.pt',map_location='cpu',weights_only=False)
      steps=job['active_steps'];prefix=None
      if steps==2:prefix=r['prefix'].cuda()
      elif steps==4:
       if 'prefix4' in r:prefix=r['prefix4'].cuda()
       else:
        with student.original():prefix=student.freeze_prefix(student.noise(r['seed']),bank['conditions'][pid].cuda(),4)
        for p in params:p.requires_grad_(False)
      elif steps!=10:raise ValueError('Unsupported activation policy')
      im=student.sample(student.noise(r['seed']),bank['conditions'][pid].cuda(),steps if prefix is not None else 0,checkpointing=False,prefix=prefix)
      with torch.no_grad():
       f=reward.encode_images(im,checkpointing=False).detach();score=float(reward.score(f,bank['texts'][indexes[pid]:indexes[pid]+1].cuda()))
      fs.append(f.cpu());records.append({'prompt_id':pid,'sample':j,'seed':r['seed'],'score':score,'base_score':r['score'],
         'feature_drift_squared':float((f.cpu()-r['feature']).square().sum())})
      if i<12 and j<args.offset+2:
       path=out/'images'/job['label']/f'{pid}-{j}.png';path.parent.mkdir(parents=True,exist_ok=True)
       Image.fromarray((im[0].detach().cpu().permute(1,2,0).numpy()*255).round().astype('uint8')).save(path)
     features[pid]=torch.cat(fs);write(job['label']+'/scores.json',records)
     print(json.dumps({'label':job['label'],'completed_prompts':i+1,'expected_prompts':len(selected),'elapsed_seconds':time.monotonic()-start}),flush=True)
    torch.save(features,out/job['label']/'features.pt')
    write(job['label']+'/protocol.json',{'checkpoint':job,'split':args.split,'samples_per_prompt':args.samples,'prompt_ids':[r['prompt_id'] for r in selected],
      'inference':'Original frozen prefix, LoRA active only on the declared final denoising steps;10 means always-on.',
      'paired_baseline':'Identical prompts, noise seeds, scheduler, resolution, and frozen base.'})
   write('complete.json',{'jobs':jobs,'seconds':time.monotonic()-start})
 except BaseException:
  write('failure.json',{'traceback':traceback.format_exc()});raise
if __name__=='__main__':main()
