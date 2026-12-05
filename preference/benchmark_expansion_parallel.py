"""Bounded 10-worker extraction benchmark on 1,280 existing images."""
import argparse,json,os,subprocess,sys,time
from pathlib import Path
from plan_random_expansion import write_json
p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);a=p.parse_args()
root=Path('/opt/siglip-attention');code=root/'expand-360k-v1/code';a.out.mkdir(parents=True,exist_ok=True)
assert os.cpu_count()>=80
info=json.loads((root/'attention-cache/index.json').read_text())
spec=dict(manifest=info['manifest'],revision=info['revision'],keys=dict(image=info['images'][:1280],text=info['texts'][:40]))
write_json(a.out/'index.json',spec)
procs=[];logs=[];deadline=time.time()+600
try:
 for i in range(10):
  log=(a.out/f'worker-{i:03d}.log').open('a');logs.append(log)
  args=[sys.executable,str(code/'extract_random_expansion.py'),'--data',str(root/'overnight-data'),'--out',str(a.out),'--workers','10','--worker',str(i),'--threads','8','--deadline',str(deadline)]
  procs.append(subprocess.Popen(args,stdout=log,stderr=subprocess.STDOUT,env=dict(os.environ,OMP_NUM_THREADS='8',MKL_NUM_THREADS='8',OPENBLAS_NUM_THREADS='1',TOKENIZERS_PARALLELISM='false')))
 codes=[p.wait(timeout=max(1,deadline-time.time())) for p in procs];assert all(c==0 for c in codes),codes
 summaries=[json.loads((a.out/f'worker-{i:03d}/image-summary.json').read_text()) for i in range(10)]
 elapsed=max(s['end_monotonic'] for s in summaries)-min(s['start_monotonic'] for s in summaries)
 report=dict(images=sum(s['items'] for s in summaries),seconds=elapsed,images_per_second=sum(s['items'] for s in summaries)/elapsed,workers=10,threads_per_worker=8,success=True)
 assert report['images']>0,'Use a fresh benchmark directory rather than reusing completed timings'
 write_json(a.out/'report.json',report);print(json.dumps(report),flush=True)
finally:
 for p in procs:
  if p.poll() is None:p.kill();p.wait()
 for f in logs:f.close()
