"""Analyze the collected broad geometry on CPU while GPU training continues."""
import datetime,json,subprocess,sys,time
from pathlib import Path
HERE=Path(__file__).resolve().parent
def execute(name,args,timeout=1200):
 print(json.dumps({'starting_analysis':name,'utc':datetime.datetime.now(datetime.timezone.utc).isoformat()}),flush=True)
 subprocess.run([sys.executable,str(HERE/name),*args],check=True,timeout=timeout)
def main():
 deadline=datetime.datetime(2026,12,4,18,tzinfo=datetime.timezone.utc)
 while not (HERE/'collection-geometry-receipt.json').exists():
  if datetime.datetime.now(datetime.timezone.utc)>deadline:raise TimeoutError('Broad geometry was not collected before CPU analysis deadline')
  time.sleep(30)
 geometry=str(HERE/'collected/main512/geometry.pt');conditioning=str(HERE/'collected/spot512/conditioning.pt');head=str(HERE/'collected/spot512/reward-head.pt')
 common=['--geometry',geometry,'--conditioning',conditioning,'--head',head]
 execute('analyze_geometry_stability.py',common+['--output',str(HERE/'main-geometry-stability.json')])
 execute('analyze_teacher_quality.py',common+['--manifest',str(HERE/'data/teacher-manifest.json'),'--labels',str(HERE/'metadata-selection-audit-selected-uids.json'),'--output',str(HERE/'main-teacher-quality.json')])
 execute('analyze_human_agreement.py',['--teacher-quality',str(HERE/'main-teacher-quality.json'),'--output',str(HERE/'main-human-agreement.json')])
 execute('analyze_feature_headroom.py',common+['--iterations','50','--output',str(HERE/'main-feature-headroom.json')],timeout=5400)
 execute('build_report.py',[])
 print(json.dumps({'broad_cpu_analysis_complete':True}),flush=True)
if __name__=='__main__':main()
