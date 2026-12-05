"""Bounded current-task staging; does not launch or alter any cloud resource."""
import datetime,json,subprocess,time
from pathlib import Path
HERE=Path(__file__).resolve().parent
VM='cs329h-dpo-diag-20261203'
GC=['sh',str(HERE/'gcloud.sh')]
OPTIONS=['--project=project-d7740101-852d-4c59-87c','--zone=us-central1-c','--tunnel-through-iap','--ssh-key-file=/private/tmp/spot512-key','--quiet']
def run(args,timeout=900):
 return subprocess.run(GC+args+OPTIONS,check=True,text=True,stdout=subprocess.PIPE,stderr=subprocess.PIPE,timeout=timeout)
def main():
 deadline=time.monotonic()+7200
 while not (HERE/'training-teachers.receipt.json').exists():
  if time.monotonic()>deadline:raise TimeoutError('Complete training bundle was not published within2 hours')
  time.sleep(30)
 for name in ['training-teachers.tgz','training-teachers.receipt.json','accept_training_bundle.py']:
  run(['compute','scp',str(HERE/name),VM+':/tmp/'+name]);print(json.dumps({'uploaded':name}),flush=True)
 result=run(['compute','ssh',VM,'--command=sudo /opt/cs329h/venv/bin/python /tmp/accept_training_bundle.py'])
 print(result.stdout,flush=True)
 (HERE/'training-data-staging.json').write_text(json.dumps({'completed_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'verification_output':result.stdout,'vm':VM,'zone':'us-central1-c'},indent=2)+'\n')
if __name__=='__main__':main()
