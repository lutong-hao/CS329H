"""Bounded foreground monitoring for the current authorized OT run."""
import json, subprocess, time
from pathlib import Path
HERE=Path(__file__).resolve().parent
remote="""sudo python3 - <<'PYREMOTE'
from pathlib import Path
import json
p=Path('/opt/cs329h/results/ot-comparison')
f=p/'resume-progress.jsonl' if (p/'resume-progress.jsonl').exists() else p/'progress.jsonl'
last=json.loads(f.read_text().splitlines()[-1]) if f.exists() else None
print(json.dumps({'progress':last,'updates':len(list((p/'updates').glob('*.json'))),'complete':(p/'complete.json').exists(),'partial':json.loads((p/'resume-partial.json').read_text()) if (p/'resume-partial.json').exists() else (json.loads((p/'partial.json').read_text()) if (p/'partial.json').exists() else None)}))
PYREMOTE"""
args=['/private/tmp/cs329h-gcloud','compute','ssh','cs329h-dpo-diag-20261203','--project=project-d7740101-852d-4c59-87c','--zone=us-central1-c','--tunnel-through-iap','--ssh-key-file=/private/tmp/cs329h-diagnostic-key','--quiet','--command='+remote]
last_updates=6
for attempt in range(140):
    result=subprocess.run(args,text=True,capture_output=True,timeout=55)
    if result.returncode:
        print(json.dumps({'monitor_error':result.stderr[-1500:]}),flush=True)
    else:
        rows=[line for line in result.stdout.splitlines() if line.startswith('{')]
        if not rows:raise RuntimeError(result.stdout)
        status=json.loads(rows[-1]);(HERE/'latest-status.json').write_text(json.dumps(status,indent=2)+'\n')
        print(json.dumps(status),flush=True)
        if status['updates']>last_updates or status['complete'] or status['partial']:
            collected=subprocess.run(['bash',str(HERE/'collect-europe.sh')],capture_output=True,text=True,timeout=240)
            print(json.dumps({'collection_exit_code':collected.returncode,'updates':status['updates'],'error':collected.stderr[-1500:] if collected.returncode else None}),flush=True)
            if collected.returncode==0:last_updates=status['updates']
        if status['complete'] or status['partial']:break
    time.sleep(45)
