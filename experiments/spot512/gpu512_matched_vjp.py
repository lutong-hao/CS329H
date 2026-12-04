"""Matched actual OT cotangents at512px: full10 versus genuine gated2 derivatives."""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import argparse,json,time,gc
from pathlib import Path
import torch
from .runtime.config import Config
from .runtime.models import StudentSampler,PickScoreFeatures
from .runtime.numerics import strict_numerics
from .tensor_utils import flat
from .spot_controls import loss_and_cotangents
class Trace:
 def __init__(self):self.values={}
 def record(self,name,value):
  self.values[name]=value
  if value.requires_grad:value.retain_grad()
 def norms(self):return {name:float(t.grad.detach().double().norm()) for name,t in self.values.items() if t.grad is not None}
def main():
 ap=argparse.ArgumentParser()
 ap.add_argument('--cache',default='output/spot512/collected/spot512')
 ap.add_argument('--geometry',required=True,help='Geometry fitted to the four predeclared diagnostic prompts')
 ap.add_argument('--output',default='output/spot512/collected/matched-vjp512')
 args=ap.parse_args();cache=Path(args.cache);out=Path(args.output);out.mkdir(parents=True,exist_ok=True)
 bank=torch.load(cache/'conditioning.pt',map_location='cpu',weights_only=False)
 geom=torch.load(args.geometry,map_location='cpu',weights_only=False)
 if len(geom['prompt_ids'])!=4:raise ValueError('This bounded diagnostic requires exactly four training prompts')
 cfg=Config(**bank['config']);ids=geom['prompt_ids'];torch.manual_seed(329);torch.set_num_threads(4)
 records={pid:[torch.load(cache/'cache'/str(pid)/f'{j:03d}.pt',map_location='cpu',weights_only=False) for j in range(16)] for pid in ids}
 features=[torch.cat([r['feature'] for r in records[pid]]).double() for pid in ids]
 metrics,cots=loss_and_cotangents(features,features,[geom['teacher_features'][p] for p in ids],geom['U'],geom['local_root'])
 rows=[];start=time.monotonic()
 with strict_numerics(True):
  torch.use_deterministic_algorithms(True,warn_only=False)
  s=StudentSampler(cfg,trainable=True);reward=PickScoreFeatures(cfg);params=s.parameters()
  with torch.no_grad():
   for p,q in zip(params,bank['initial_parameters']):p.copy_(q)
  s.pipe.text_encoder.to('cpu');torch.cuda.empty_cache()
  for i,pid in enumerate(ids):
   for j,r in enumerate(records[pid][:2]):
    vectors={};item={'prompt_id':pid,'sample':j,'seed':r['seed'],'feature_cotangent_norm':float(cots[i][j].norm())}
    for horizon in [2,10]:
     tick=time.monotonic();trace=Trace();torch.cuda.reset_peak_memory_stats()
     im=s.sample(s.noise(r['seed']),bank['conditions'][pid].cuda(),horizon,checkpointing=True,
          prefix=r['prefix'].cuda() if horizon==2 else None,trace=trace)
     f=reward.encode_images(im,checkpointing=True,trace=trace);error=float((f.detach().cpu().double()-features[i][j:j+1]).abs().max())
     if error>1e-6:raise RuntimeError(f'Matched forward differs from cached baseline: {error}')
     input_name=f'denoise/{10-horizon:02d}/input'
     all_grads=torch.autograd.grad(f,params+[trace.values[input_name]],grad_outputs=cots[i][j:j+1].float().cuda(),allow_unused=True)
     gg=all_grads[:-1]
     g=flat(gg,params);assert torch.isfinite(g).all();vectors[horizon]=g.double();adjoints=trace.norms()
     adjoints[input_name]=float(all_grads[-1].detach().double().norm())
     item[str(horizon)]={'parameter_gradient_norm':float(g.double().norm()),'forward_feature_max_error':error,
          'seconds':time.monotonic()-tick,'adjoint_norms':adjoints,'peak_allocated_bytes':torch.cuda.max_memory_allocated()}
     if horizon==10:
      item['early8_backward_amplification']=adjoints['denoise/00/input']/adjoints['denoise/08/input']
      item['last2_backward_amplification']=adjoints['denoise/08/input']/adjoints['denoise/09/output']
     del im,f,gg,g,trace,all_grads;gc.collect();torch.cuda.empty_cache()
    a,b=vectors[2],vectors[10]
    item['full_to_tail_parameter_norm_ratio']=float(b.norm()/a.norm())
    item['full_tail_parameter_cosine']=float(torch.nn.functional.cosine_similarity(a,b,dim=0))
    rows.append(item)
    (out/'results.json').write_text(json.dumps({'objective':metrics,'examples':rows,'seconds':time.monotonic()-start,
       'scope':'First2 fixed seeds on each of4 training prompts; actual OT cotangents, identical initial weights and forward images. Directional amplification, not an operator-norm bound. No selection by full-gradient magnitude.'},indent=2))
    print(json.dumps({k:v for k,v in item.items() if k not in ['2','10']}),flush=True)
 (out/'complete.json').write_text(json.dumps({'examples':len(rows),'seconds':time.monotonic()-start}))
if __name__=='__main__':main()
