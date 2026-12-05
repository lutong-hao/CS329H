from pathlib import Path
import hashlib,json,math,os,shutil,subprocess,sys,time
import torch
r=Path('/mnt/pickapic360k/train-360k-v1')
sys.path.insert(0,str(r/'code-v3-phase'))
from common import save
from frozen_sweep_common import atomic_json
from regularization_phase import switch_phase
from smoke_regularization_phase import equal
torch.set_num_threads(1)
proof=json.loads((r/'preflight-very-strong-phase/passed.json').read_text())
assert proof['exact_resume'] and proof['weights_updated']
request=json.loads((r/'very-strong-phase-request.json').read_text())
launch=json.loads((r/'sweep.json').read_text())
name='continue-final-lr1e-5'
assert next(t for t in launch['trials'] if t['name']==name)['wandb_run_id']=='86bda784442d'
deadline=float((r/'deadline').read_text())
assert deadline==1795570322.0327814 and time.time()+1800<deadline
outer='cs329h-train360k.service';inner='cs329h-train360k-workers.service'
def active(unit):
 return subprocess.run(['systemctl','is-active','--quiet',unit]).returncode==0
def sudo(*args):
 return subprocess.run(['sudo',*args],check=True)
assert active(outer) and active(inner)
folder=r/'phase-transitions'/time.strftime('%Y%m%dT%H%M%SZ',time.gmtime())
folder.mkdir(parents=True)
shutil.copy2(r/'sweep.json',folder/'sweep-before.json')
shutil.copy2(r/'trials'/name/'protocol.json',folder/'protocol-before.json')
atomic_json(folder/'request.json',request)
sudo('systemctl','kill','--kill-whom=main','--signal=SIGTERM',inner)
end=time.time()+300
while active(inner) or active(outer):
 if time.time()>end: raise RuntimeError('Timed out waiting for graceful group checkpoint; existing shutdown protection remains')
 time.sleep(2)
sudo('shutdown','-c')
sudo('systemctl','stop','cs329h-checkpoint-archive.service')
committed=False
before=None
try:
 snapshots={}
 for trial in launch['trials']:
  n=trial['name'];d=r/'trials'/n
  report=json.loads((d/'session-report.json').read_text())
  assert report['status']=='paused',report
  p=folder/(n+'-before.pt');os.link(d/'last.pt',p)
  state=torch.load(p,map_location='cpu',weights_only=True)
  assert state['step']==report['step']
  snapshots[n]=dict(step=state['step'],sha256=hashlib.sha256(p.read_bytes()).hexdigest(),checkpoint=str(p))
  if n==name: before=state
  else: del state
 changed=switch_phase(before,**request)
 for key in before:
  if key not in ('config','optimizer'): assert equal(before[key],changed[key]),key
 assert equal(before['optimizer']['state'],changed['optimizer']['state'])
 trial=next(t for t in launch['trials'] if t['name']==name)
 trial.update(dropout=request['dropout'],weight_decay=request['weight_decay'],wandb_run_id=request['wandb_run_id'],wandb_name=request['wandb_name'],regularization_phase=changed['config']['regularization_phase'])
 save(r/'trials'/name/'last.pt',changed)
 atomic_json(r/'sweep.json',launch)
 for n,s in snapshots.items():
  if n!=name: assert hashlib.sha256((r/'trials'/n/'last.pt').read_bytes()).hexdigest()==s['sha256']
 assert float((r/'deadline').read_text())==deadline
 receipt=dict(changed_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),trial=name,phase=request,phase_metadata=changed['config']['regularization_phase'],snapshots=snapshots,deadline=deadline,epochs=8,batch_size=128,max_updates=22504,weights_optimizer_moments_rng_history_preserved=True,other_trials_settings_unchanged=True,group_gracefully_checkpointed=True,vm_restarted=False,proof=proof)
 atomic_json(folder/'receipt.json',receipt)
 atomic_json(r/'very-strong-phase-receipt.json',receipt)
 committed=True
 print(json.dumps(receipt),flush=True)
finally:
 if not committed:
  shutil.copy2(folder/'sweep-before.json',r/'sweep.json')
  if before is not None: save(r/'trials'/name/'last.pt',before)
 code='code-v3-phase' if committed else 'code-v2-regularized'
 sudo('systemd-run','--unit=cs329h-train360k','--collect','--property=RuntimeMaxSec='+str(math.ceil(deadline-time.time())+120),'--property=TimeoutStopSec=300','/bin/bash',str(r/code/'run_expanded_training.sh'))
print('Training launcher resumed; deadline unchanged.',flush=True)
