import json, time
from pathlib import Path
import numpy as np
base=Path('/opt/siglip-attention/expand-360k-v1'); run=Path('/mnt/pickapic360k/run')
result={'checked_utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),'complete':(run/'complete').exists()}
for label,path in [('metadata',base/'plan/progress.json'),('plan',base/'plan/report.json'),('approval',base/'approval.json'),('materialization',run/'data/progress.json'),('audit',run/'data/audit.json'),('cache_status',run/'cache/status.json')]:
 if path.exists(): result[label]=json.loads(path.read_text())
for label,path in [('exit_code',run/'exit-code'),('session_exit_code',base/'session-exit-code')]:
 if path.exists(): result[label]=path.read_text().strip()
workers=[]
for p in sorted((run/'cache').glob('worker-*')):
 if not p.is_dir():continue
 w={'worker':p.name}
 for kind in ['image','text']:
  path=p/(kind+'_done.npy')
  if path.exists():
   a=np.load(path,mmap_mode='r');w[kind]={'done':int(a.sum()),'total':int(a.size)}
 progress=p/'progress.json'
 if progress.exists():w['progress']=json.loads(progress.read_text())
 workers.append(w)
result['workers']=workers
print(json.dumps(result,indent=2))
