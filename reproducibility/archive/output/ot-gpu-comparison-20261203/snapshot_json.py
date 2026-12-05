"""Read-only lightweight backup of completed GPU JSON diagnostics between archives."""
import json
from pathlib import Path
import subprocess

HERE = Path(__file__).resolve().parent
REMOTE = """python3 - <<'REMOTE_PY'
import json
from pathlib import Path
root=Path('/opt/cs329h/results')
groups=['ot-comparison','ot-step-scale','ot-sampler-control','ot-adjoint-trace','ot-tail-control','ot-small-step-control']
result={}
for group in groups:
 for path in (root/group).rglob('*.json'):
  try: result[str(path.relative_to(root))]=json.loads(path.read_text())
  except (FileNotFoundError,json.JSONDecodeError): pass
print(json.dumps(result))
REMOTE_PY"""

def main():
    command=['/private/tmp/cs329h-gcloud','compute','ssh','cs329h-dpo-diag-20261203',
             '--project=project-d7740101-852d-4c59-87c','--zone=us-central1-c',
             '--tunnel-through-iap','--ssh-key-file=/private/tmp/cs329h-diagnostic-key',
             '--quiet','--command='+REMOTE]
    response=subprocess.run(command,check=True,capture_output=True,text=True,timeout=55)
    payload=json.loads(response.stdout)
    for relative,value in payload.items():
        path=HERE/'json-snapshots'/relative
        path.parent.mkdir(parents=True,exist_ok=True)
        tmp=path.with_suffix('.json.tmp')
        tmp.write_text(json.dumps(value,indent=2)+'\n')
        tmp.replace(path)
    print(json.dumps({'saved_json_files':len(payload),'complete_groups':[p.split('/')[0] for p in payload if p.endswith('/complete.json')]}))

if __name__=='__main__':main()
