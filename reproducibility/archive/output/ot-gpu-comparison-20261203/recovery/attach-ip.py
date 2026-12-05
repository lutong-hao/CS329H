import json,subprocess,time
from pathlib import Path
args=['/private/tmp/cs329h-gcloud','compute','instances','add-access-config','cs329h-dpo-diag-20261203','--project=project-d7740101-852d-4c59-87c','--zone=us-central1-c','--network-interface=nic0','--quiet']
for attempt in range(8):
 r=subprocess.run(args,text=True,capture_output=True)
 if r.returncode==0:
  print('Temporary external IP attached to the exact authorized recovery VM.',flush=True);break
 if 'Constraint constraints/compute.vmExternalIpAccess violated' not in r.stderr:raise RuntimeError(r.stderr)
 print('Waiting for single-VM policy propagation.',flush=True);time.sleep(20)
else:raise SystemExit('Single-VM policy did not propagate within bounded retry window')
