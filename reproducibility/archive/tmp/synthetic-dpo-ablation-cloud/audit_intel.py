from pathlib import Path
import json,torch
from synthetic.adaptive import broad_world
from synthetic.focused import preference_pool
from synthetic.benchmark import tensor_hash
from synthetic.highdim import MemoryBoundWorld
from synthetic.run import load_state
root=Path('/mnt/synthetic-archive/home/gabrielvisotsky')
archive=root/'style-reward-rank64-20261128/results'
plan=json.loads((archive/'protocol.json').read_text())['plan']
print('PLAN',plan['reward_contexts'],plan['reward_item_noise'],plan['preference_pairs'],flush=True)
print('CPU',torch.backends.cpu.get_cpu_capability(),flush=True)
f=load_state(root/'overnight64/frozen/seed0.pt','cpu')
for styles in [3,8,16,32]:
 folder=archive/f'styles{styles}_rank8/seed0';cfg=json.loads((folder/'config.json').read_text())
 expected=dict(training_pairs_sha256=f['observed_train_sha256'],validation_sha256=f['validation_sha256']) if styles==3 else json.loads((folder/'reward/data.json').read_text())
 for mode in ['native','archived']:
  torch.set_num_threads(4);w=MemoryBoundWorld(cfg)
  if mode=='archived':
   for key in ['Q','U','V','A','eigenvalues','content']:setattr(w,key,f['world'][key])
   angles=torch.arange(styles)*(2*torch.pi/styles)
   w.styles=(torch.stack([angles.cos(),angles.sin()],dim=1)*cfg['style_radius'])@w.Q[:,8:10].T
  catalog,_=preference_pool(w,cfg,1)
  pools,_=preference_pool(broad_world(w,plan['reward_contexts'],plan['reward_item_noise']),cfg,plan['preference_pairs'])
  train=tensor_hash(pools['train'][:4]);val=tensor_hash(catalog['val'][:4])
  print('HASH',styles,mode,'train',train==expected['training_pairs_sha256'],train,'val',val==expected['validation_sha256'],val,flush=True)
