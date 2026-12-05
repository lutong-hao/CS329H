"""Allocate at most one private replacement L4; stop at first success."""
import json,subprocess
from pathlib import Path
HERE=Path(__file__).resolve().parent
GC='/private/tmp/cs329h-gcloud';PROJECT='project-d7740101-852d-4c59-87c';VM='cs329h-dpo-diag-20261203'
choices=[('us-central1-c', 'g2-standard-4', 'SPOT'), ('us-central1-a', 'g2-standard-4', 'SPOT'), ('us-central1-b', 'g2-standard-4', 'SPOT'), ('us-west4-a', 'g2-standard-4', 'SPOT'), ('us-west4-c', 'g2-standard-4', 'SPOT'), ('us-west1-a', 'g2-standard-4', 'SPOT'), ('us-west1-b', 'g2-standard-4', 'SPOT'), ('us-east4-a', 'g2-standard-4', 'SPOT'), ('us-east4-c', 'g2-standard-4', 'SPOT'), ('europe-west1-b', 'g2-standard-4', 'SPOT'), ('europe-west1-c', 'g2-standard-4', 'SPOT'), ('europe-west2-a', 'g2-standard-4', 'SPOT'), ('europe-west2-b', 'g2-standard-4', 'SPOT'), ('us-central1-c', 'g2-standard-8', 'SPOT'), ('us-central1-a', 'g2-standard-8', 'SPOT'), ('us-central1-b', 'g2-standard-8', 'SPOT'), ('us-west4-a', 'g2-standard-8', 'SPOT'), ('us-west4-c', 'g2-standard-8', 'SPOT'), ('us-west1-a', 'g2-standard-8', 'SPOT'), ('us-west1-b', 'g2-standard-8', 'SPOT'), ('us-east4-a', 'g2-standard-8', 'SPOT'), ('us-east4-c', 'g2-standard-8', 'SPOT'), ('europe-west1-b', 'g2-standard-8', 'SPOT'), ('europe-west1-c', 'g2-standard-8', 'SPOT'), ('europe-west2-a', 'g2-standard-8', 'SPOT'), ('europe-west2-b', 'g2-standard-8', 'SPOT')]
for zone,machine,provisioning in choices:
 live=json.loads(subprocess.check_output([GC,'compute','instances','list','--project='+PROJECT,'--filter=name='+VM,'--format=json(name,status,zone)'],text=True))
 if live:raise RuntimeError('An instance already exists; refusing another launch: '+str(live))
 print(json.dumps({'attempt':{'zone':zone,'machine':machine,'provisioning':provisioning},'external_ip':False}),flush=True)
 args=[GC,'compute','instances','create',VM,'--project='+PROJECT,'--zone='+zone,'--machine-type='+machine,'--image=pytorch-2-9-cu129-ubuntu-2204-nvidia-580-v20261125','--image-project=deeplearning-platform-release','--boot-disk-size=150GB','--boot-disk-type=pd-balanced','--boot-disk-auto-delete','--provisioning-model='+provisioning,'--maintenance-policy=TERMINATE','--no-restart-on-failure','--max-run-duration=3h','--instance-termination-action=DELETE','--no-service-account','--no-scopes','--no-address','--tags='+VM,'--labels=purpose=pickscore-diagnostics,budget-usd=25,disposable=true','--metadata-from-file=startup-script='+str(HERE/'bootstrap.sh'),'--format=json','--quiet']
 result=subprocess.run(args,capture_output=True,text=True)
 (HERE/f'capacity-{zone}-{machine}-{provisioning}.json').write_text(json.dumps({'returncode':result.returncode,'stdout':result.stdout,'stderr':result.stderr},indent=2)+'\n')
 if result.returncode==0:
  instances=json.loads(result.stdout);assert len(instances)==1
  (HERE/'instance-europe.json').write_text(json.dumps(instances,indent=2)+'\n')
  (HERE/'chosen-placement.json').write_text(json.dumps({'zone':zone,'machine':machine,'provisioning':provisioning,'external_ip':False},indent=2)+'\n')
  print(json.dumps({'launched':True,'zone':zone,'machine':machine,'provisioning':provisioning}),flush=True);break
 print(json.dumps({'launch_failed':True,'zone':zone,'machine':machine,'provisioning':provisioning,'reason':result.stderr[-1400:]}),flush=True)
else:raise SystemExit('All listed nearby placements exhausted; no successful launch.')
