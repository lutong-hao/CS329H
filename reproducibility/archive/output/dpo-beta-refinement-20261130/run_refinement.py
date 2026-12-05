"""Paired beta refinement using original overnight64 frozen inputs and training code."""
import argparse,fcntl,json,time,sys
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('protocol',type=Path);args=p.parse_args()
root=args.root.resolve();sys.path.insert(0,str(root))
from synthetic.overnight import Seed,path_name,train_to
from synthetic.supplement import completed
from synthetic.run import save_json
plan=json.loads(args.protocol.read_text());out=root/'supplements'/plan['name'];out.mkdir(exist_ok=True,parents=True)
if (out/'protocol.json').exists():assert json.loads((out/'protocol.json').read_text())==plan
else:save_json(out/'protocol.json',plan)
assert json.loads((root/'results/status.json').read_text())['status']=='finished'
with (root/'results/campaign.lock').open('a') as lock:
 fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 start=time.time();rows=[];sources=[];seeds={};total=len(plan['seeds'])*len(plan['betas'])
 for beta in plan['betas']:
  spec=dict(method='dpo',lr=plan['lr'],beta=beta)
  for n in plan['seeds']:
   if time.time()-start > plan['max_hours']*3600-180:
    save_json(out/'status.json',dict(status='paused_runtime_limit',completed=len(rows),total=total));sys.exit(2)
   save_json(out/'status.json',dict(status='running',completed=len(rows),total=total,seed=n,beta=beta,started=start))
   dest=out/'results'/f'seed{n}'/path_name(spec);row=None
   for base in [root/p for p in plan['reuse_results']]+[out/'results']:
    source=base/f'seed{n}'/path_name(spec)/'step8000';row=completed(source,n,spec,8000)
    if row is not None:break
   if row is None:
    if n not in seeds:seeds[n]=Seed(root,n)
    dest.mkdir(parents=True,exist_ok=True)
    train_to(seeds[n],spec,plan['steps'],dest)
    source=dest/'step8000';row=completed(source,n,spec,8000);assert row is not None
   rows.append(row);sources.append(str(source));save_json(out/'metrics.json',rows);save_json(out/'sources.json',sources)
   print(json.dumps(dict(completed=len(rows),total=total,seed=n,beta=beta,source=str(source))),flush=True)
 save_json(out/'status.json',dict(status='finished',completed=len(rows),total=total,elapsed_seconds=time.time()-start))
