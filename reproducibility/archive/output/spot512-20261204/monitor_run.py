"""Current-task read-only monitoring and artifact collection, with an absolute end."""
import datetime,json,subprocess,sys,time
from pathlib import Path
from stage_when_ready import run,HERE,VM
def collect(group):
 subprocess.run([sys.executable,str(HERE/'collect_results.py'),group],check=True,timeout=1500)
def main():
 run(['compute','scp',str(HERE/'remote_status.py'),VM+':/tmp/spot512-status.py'])
 previous=None;last_milestone=0;failures=0
 while datetime.datetime.now(datetime.timezone.utc)<datetime.datetime(2026,12,4,20,7,tzinfo=datetime.timezone.utc):
  try:
   result=run(['compute','ssh',VM,'--command=/opt/cs329h/venv/bin/python /tmp/spot512-status.py'],timeout=90)
   status=json.loads(result.stdout);status['checked_utc']=datetime.datetime.now(datetime.timezone.utc).isoformat()
   (HERE/'latest-remote-status.json').write_text(json.dumps(status,indent=2)+'\n');failures=0
   event=(int((status.get('cache') or {}).get('completed',0))//128,status['train_data_ready'],status['geometry_ready'],status['main_updates'],status['eval_images']//64,bool(status['eval_complete']),bool(status['main_failure']))
   if event!=previous:print(json.dumps(status),flush=True);previous=event
   if status['cache_complete'] and not (HERE/'collection-baseline-receipt.json').exists():collect('baseline')
   if status['geometry_ready'] and not (HERE/'collection-geometry-receipt.json').exists():collect('geometry')
   milestone=status['main_updates']//8
   if milestone>last_milestone:
    collect('main');last_milestone=milestone
   if status['eval_complete'] and status['roundtrip']:
    collect('final');print(json.dumps({'monitor_complete':True,'reason':'Final evaluation and adapter roundtrip collected; cleanup still requires main agent.'}),flush=True);return
  except Exception as error:
   failures+=1;print(json.dumps({'monitor_error':str(error),'consecutive_errors':failures}),flush=True)
   if failures>=3:raise
  time.sleep(60)
 print(json.dumps({'monitor_deadline_reached':True,'action':'Main agent must collect final artifacts and clean up immediately.'}),flush=True)
if __name__=='__main__':main()
