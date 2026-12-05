from pathlib import Path
import json,time,subprocess,sys
p=Path('/mnt/pickapic360k/train-360k-v1');sys.path.insert(0,str(p/'code-v2-regularized'))
import torch
from frozen_sweep_common import atomic_json,MODEL_CONFIG
smoke=json.loads((p/'preflight-regularized-v2/smoke-passed.json').read_text())
assert smoke['all_rows_have_features'] and smoke['trials']==[dict(trial='scratch-lr3e-5-reg',exact_resume=True,optimizer_step=2,weights_changed=True)]
proof=json.loads((p/'preflight-regularized-v2/regularization-structure.json').read_text());assert proof['same_initial_weights'] and proof['same_evaluation_logits'] and proof['baseline_configs_unchanged']
state=torch.load(p/'preflight-regularized-v2/smoke/scratch-lr3e-5-reg/resumed/trials/scratch-lr3e-5-reg/last.pt',map_location='cpu',weights_only=True)
assert state['config']['dropout']==.2 and state['config']['model']['dropout']==.2 and state['config']['weight_decay']==.1
assert [g['weight_decay'] for g in state['optimizer']['param_groups']]==[.1,0.]
del state
old=json.loads((p/'sweep.json').read_text());new=json.loads((p/'sweep-with-regularization.json').read_text())
assert new['trials'][:2]==old['trials'] and len(new['trials'])==3
assert not (p/'sweep-two-trials.json').exists()
subprocess.run(['sudo','systemctl','kill','--kill-whom=main','--signal=SIGTERM','cs329h-train360k-workers.service'],check=True)
tick=time.monotonic()
while any(subprocess.run(['systemctl','is-active','--quiet',unit]).returncode==0 for unit in ['cs329h-train360k-workers.service','cs329h-train360k.service']):
 assert time.monotonic()-tick<240,'Timed out waiting for graceful checkpoints'
 time.sleep(2)
report=json.loads((p/'session-report.json').read_text())
for name,r in report['trials'].items():
 assert r['status']=='paused' and r['step']>=44
 st=torch.load(p/'trials'/name/'last.pt',map_location='cpu',weights_only=True)
 assert st['step']==r['step'] and st['config']['model']==MODEL_CONFIG and st['config']['weight_decay']==.02
 del st
(p/'sweep-two-trials.json').write_text((p/'sweep.json').read_text())
atomic_json(p/'sweep.json',new)
combined=json.loads((p/'smoke-passed.json').read_text());combined['trials']+=smoke['trials'];combined['regularization_structure']=proof
atomic_json(p/'smoke-passed.json',combined)
cfg=json.loads((p/'execution-settings.json').read_text());cfg.update(native_runtime_hours=88,workers=3,estimated_maximum_compute_usd=88*.403216,estimated_maximum_session_usd_including_existing_disks_and_ip=88*(.403216+.005+144/730),estimated_parallel_hours=85,estimated_hours_per_epoch=10.625,source='three-worker live benchmark and regularized exact-resume smoke',budget_scope='compute for this bounded VM session; retained storage separately approved')
cfg['total_compute_including_prior_estimate_usd']=cfg['estimated_maximum_compute_usd']+cfg['prior_compute_usd_approx']
assert cfg['estimated_maximum_compute_usd']<cfg['maximum_compute_usd']==40
atomic_json(p/'execution-settings.json',cfg)
receipt=dict(activated_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),saved_trials=report['trials'],added_trial=new['trials'][-1],settings=cfg,regularization_smoke_passed=True)
atomic_json(p/'three-run-activation.json',receipt)
print(json.dumps(receipt),flush=True)
subprocess.run(['sync'],check=True)
