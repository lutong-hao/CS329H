"""Monitor already queued follow-up GPU checks without creating resources."""
import json,subprocess,time
from pathlib import Path
HERE=Path(__file__).resolve().parent
remote="""sudo python3 - <<'PYREMOTE'
from pathlib import Path
import json
root=Path('/opt/cs329h/results');groups={}
for name in ['ot-step-scale','ot-sampler-control','ot-adjoint-trace']:
 p=root/name;f=p/'progress.jsonl';last=json.loads(f.read_text().splitlines()[-1]) if f.exists() and f.stat().st_size else None
 groups[name]={'progress':last,'complete':(p/'complete.json').exists(),'partial':json.loads((p/'partial.json').read_text()) if (p/'partial.json').exists() else None}
print(json.dumps({'groups':groups,'finished':(root/'adjoint.finished').exists(),'skipped':(root/'followups.skipped').exists()}))
PYREMOTE"""
args=['/private/tmp/cs329h-gcloud','compute','ssh','cs329h-dpo-diag-20261203','--project=project-d7740101-852d-4c59-87c','--zone=us-central1-c','--tunnel-through-iap','--ssh-key-file=/private/tmp/cs329h-diagnostic-key','--quiet','--command='+remote]
last_complete=0
for attempt in range(120):
 result=subprocess.run(args,text=True,capture_output=True,timeout=55)
 if result.returncode:print(json.dumps({'monitor_error':result.stderr[-1500:]}),flush=True)
 else:
  rows=[l for l in result.stdout.splitlines() if l.startswith('{')]
  if not rows:raise RuntimeError(result.stdout)
  status=json.loads(rows[-1]);(HERE/'latest-followup-status.json').write_text(json.dumps(status,indent=2)+'\n');print(json.dumps(status),flush=True)
  complete=sum(g['complete'] for g in status['groups'].values())
  if complete>last_complete or status['finished'] or status['skipped']:
   result=subprocess.run(['bash',str(HERE/'collect-europe.sh')],capture_output=True,text=True,timeout=300)
   print(json.dumps({'collection_exit_code':result.returncode,'complete_groups':complete,'error':result.stderr[-1500:] if result.returncode else None}),flush=True)
   if result.returncode==0:last_complete=complete
  if status['finished'] or status['skipped']:break
 time.sleep(45)
