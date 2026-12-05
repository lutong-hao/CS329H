from pathlib import Path
import json,torch
from synthetic.focused import preference_pool
from synthetic.highdim import MemoryBoundWorld
from synthetic.run import load_state
from synthetic.benchmark import tensor_hash
root=Path('/mnt/synthetic-archive/home/gabrielvisotsky')
f=load_state(root/'overnight64/frozen/seed0.pt','cpu')
for styles in [8,32]:
 folder=root/'style-reward-rank64-20261128/results'/f'styles{styles}_rank8/seed0'
 cfg=json.loads((folder/'config.json').read_text());expected=json.loads((folder/'reward/data.json').read_text())['validation_sha256']
 for threads in [1,2,4,8,16]:
  torch.set_num_threads(threads)
  for mode in ['native','native_styles','archived','contiguous','pad16','pad64','batch1','batch2','batch4','batch8','batch16','batch32']:
   w=MemoryBoundWorld(cfg)
   if mode!='native':
    for key in ['Q','U','V','A','eigenvalues','content']:setattr(w,key,f['world'][key])
    angles=torch.arange(styles)*(2*torch.pi/styles);p=torch.stack([angles.cos(),angles.sin()],dim=1)*cfg['style_radius'];q=w.Q[:,8:10].T
    if mode=='archived':w.styles=p@q
    elif mode=='contiguous':w.styles=p@q.contiguous()
    elif mode.startswith('pad'):
     width=int(mode[3:]);pp=torch.zeros(max(width,styles),2);pp[:styles]=p;w.styles=(pp@q)[:styles]
    elif mode.startswith('batch'):
     batch=int(mode[5:]);w.styles=torch.cat([v@q for v in p.split(batch)])
   torch.manual_seed(cfg['seed']+711);data=w.pairs('val',cfg['eval_pairs'])
   value=tensor_hash(data[:4]);print(styles,threads,mode,value,value==expected,flush=True)
