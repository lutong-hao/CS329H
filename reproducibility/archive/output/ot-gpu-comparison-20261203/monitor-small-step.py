"""Monitor the sequential OT small-step control and save each evaluated update."""
import json
from pathlib import Path
import subprocess
import time

HERE=Path(__file__).resolve().parent
REMOTE="""python3 - <<'REMOTE_PY'
from pathlib import Path
import json
root=Path('/opt/cs329h/results/ot-small-step-control');progress=root/'resume-progress.jsonl' if (root/'resume-progress.jsonl').exists() else root/'progress.jsonl'
partial=root/'resume-partial.json' if (root/'resume-partial.json').exists() else root/'partial.json'
rows=progress.read_text().splitlines() if progress.exists() else []
updates=[]
for p in (root/'updates').glob('*.json'):
 try:
  row=json.loads(p.read_text())
  if row.get('event')=='update':updates.append(row['label'])
 except (FileNotFoundError,json.JSONDecodeError):pass
print(json.dumps({'progress':json.loads(rows[-1]) if rows else None,'updates':len(updates),'labels':updates,'complete':(root/'complete.json').exists(),'partial':json.loads(partial.read_text()) if partial.exists() else None}))
REMOTE_PY"""
COMMAND=['/private/tmp/cs329h-gcloud','compute','ssh','cs329h-dpo-diag-20261203',
         '--project=project-d7740101-852d-4c59-87c','--zone=us-central1-c',
         '--tunnel-through-iap','--ssh-key-file=/private/tmp/cs329h-diagnostic-key',
         '--quiet','--command='+REMOTE]
last_saved=1
for attempt in range(80):
    result=subprocess.run(COMMAND,text=True,capture_output=True,timeout=55)
    if result.returncode:
        print(json.dumps({'monitor_error':result.stderr[-1000:]}),flush=True)
    else:
        status=json.loads(result.stdout)
        (HERE/'latest-small-step-status.json').write_text(json.dumps(status,indent=2)+'\n')
        print(json.dumps(status),flush=True)
        if status['updates']>last_saved or status['complete'] or status['partial']:
            collected=subprocess.run(['python3',str(HERE/'collect-group.py'),'ot-small-step-control'],text=True,capture_output=True,timeout=240)
            print(json.dumps({'collection_exit_code':collected.returncode,'updates':status['updates'],'error':collected.stderr[-1000:] if collected.returncode else None}),flush=True)
            if collected.returncode==0:
                last_saved=status['updates']
                if status['complete'] or status['partial']:break
    time.sleep(45)
