"""Monitor the repaired scale sweep, backing up each completed scale's JSON."""
import json
from pathlib import Path
import subprocess
import time

HERE=Path(__file__).resolve().parent
REMOTE="""python3 - <<'REMOTE_PY'
from pathlib import Path
import json
p=Path('/opt/cs329h/results/ot-step-scale');f=p/'progress.jsonl'
rows=f.read_text().splitlines() if f.exists() else []
summaries=json.loads((p/'summaries.json').read_text()) if (p/'summaries.json').exists() else []
print(json.dumps({'progress':json.loads(rows[-1]) if rows else None,'completed_scales':len(summaries),'last_summary':summaries[-1] if summaries else None,'complete':(p/'complete.json').exists(),'partial':json.loads((p/'partial.json').read_text()) if (p/'partial.json').exists() else None}))
REMOTE_PY"""
command=['/private/tmp/cs329h-gcloud','compute','ssh','cs329h-dpo-diag-20261203',
         '--project=project-d7740101-852d-4c59-87c','--zone=us-central1-c',
         '--tunnel-through-iap','--ssh-key-file=/private/tmp/cs329h-diagnostic-key',
         '--quiet','--command='+REMOTE]
last_saved=0
for attempt in range(80):
    response=subprocess.run(command,text=True,capture_output=True,timeout=55)
    if response.returncode:
        print(json.dumps({'monitor_error':response.stderr[-1000:]}),flush=True)
    else:
        status=json.loads(response.stdout)
        (HERE/'latest-scale-status.json').write_text(json.dumps(status,indent=2)+'\n')
        print(json.dumps(status),flush=True)
        if status['completed_scales']>last_saved:
            backup=subprocess.run(['python3',str(HERE/'snapshot_json.py')],text=True,capture_output=True,timeout=65)
            if backup.returncode==0:last_saved=status['completed_scales']
            print(json.dumps({'json_backup_exit_code':backup.returncode,'scales':status['completed_scales']}),flush=True)
        if status['complete'] or status['partial']:
            backup=subprocess.run(['python3',str(HERE/'collect-group.py'),'ot-step-scale'],text=True,capture_output=True,timeout=180)
            print(json.dumps({'collection_exit_code':backup.returncode,'error':backup.stderr[-1000:] if backup.returncode else None}),flush=True)
            if backup.returncode==0:break
    time.sleep(45)
