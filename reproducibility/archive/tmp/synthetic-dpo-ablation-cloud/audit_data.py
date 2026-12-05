from pathlib import Path
import json,hashlib,copy
import torch
from synthetic.adaptive import broad_world
from synthetic.focused import preference_pool
from synthetic.benchmark import tensor_hash
from synthetic.highdim import MemoryBoundWorld
from synthetic.run import load_state

root=Path('/mnt/synthetic-archive/home/gabrielvisotsky')
old=root/'style-reward-rank64-20261128'
legacy=root/'overnight64'
for n in ['world.py','focused.py','adaptive.py','highdim.py','models.py','dpo.py','overnight.py','benchmark.py']:
 a=Path('synthetic')/n;b=old/'code/synthetic'/n
 print('CODE',n,a.read_bytes()==b.read_bytes(),flush=True)
f=load_state(legacy/'frozen/seed0.pt','cpu')
for styles in [8,32]:
 folder=old/'results'/f'styles{styles}_rank8/seed0'
 cfg=json.loads((folder/'config.json').read_text())
 expected=f['observed_train_sha256'] if styles==3 else json.loads((folder/'reward/data.json').read_text())['training_pairs_sha256']
 for mode in ['separate_products','double_sum','fma_left','fma_right']:
  torch.set_num_threads(4)
  w=MemoryBoundWorld(cfg)
  if True:
   for key in ['Q','U','V','A','eigenvalues','content']:setattr(w,key,f['world'][key])
   angles=torch.arange(styles)*(2*torch.pi/styles)
   co,si=angles.cos(),angles.sin()
   if mode=='scalar_angles':
    co=torch.stack([v.cos() for v in angles]);si=torch.stack([v.sin() for v in angles])
   proto=torch.stack([co,si],dim=1)*cfg['style_radius']
   a=proto[:,0,None];b=proto[:,1,None];u=w.Q[:,8];v=w.Q[:,9]
   if mode=='separate_products':w.styles=a*u+b*v
   if mode=='double_sum':w.styles=(a.double()*u.double()+b.double()*v.double()).float()
   if mode=='fma_left':w.styles=((a*u).double()+b.double()*v.double()).float()
   if mode=='fma_right':w.styles=(a.double()*u.double()+(b*v).double()).float()
  p,_=preference_pool(broad_world(w,2048,.5),cfg,200000)
  data=p['train'][:4]
  print('HASH',styles,mode,tensor_hash(data),expected,tensor_hash(data)==expected,flush=True)
  if styles==3:
   for i,(x,y) in enumerate(zip(data,f['pairs'])):
    print('FIELD',i,torch.equal(x,y),'max',float((x-y).abs().max()),'unequal',int((x!=y).sum()),flush=True)
   print('STYLES',torch.equal(w.styles,f['world']['styles']),float((w.styles-f['world']['styles']).abs().max()),flush=True)
