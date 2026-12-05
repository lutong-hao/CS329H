"""VM-side bounded artifact packing; never includes downloaded model caches."""
import argparse,hashlib,json,tarfile
from pathlib import Path
def main():
 ap=argparse.ArgumentParser();ap.add_argument('group',choices=['baseline','geometry','main','final','target']);a=ap.parse_args()
 root=Path('/opt/cs329h/results');files=[]
 if a.group=='baseline':
  assert (root/'spot512/cache.complete.json').exists()
  for name in ['cache','images']:
   files.extend((root/'spot512'/name).rglob('*'))
  files.extend(root/'spot512'/name for name in ['conditioning.pt','reward-head.pt','cache.complete.json','cache-progress.jsonl'])
 elif a.group=='geometry':
  assert (root/'main512/geometry.pt').exists()
  files=[root/'main512'/name for name in ['geometry.pt','geometry.json','teacher-student-separation.json','protocol.json','teacher-batch-numerics.json']]
  files.extend((root/'spot512/teachers').glob('*.pt'))
 elif a.group=='target':
  files.extend((root/'target-probe512').rglob('*'));files.extend(root.glob('target-probe512*.log'))
 else:
  for name in ['main512','heldout512','train-seen512','train-newnoise512']:
   if (root/name).exists():files.extend((root/name).rglob('*'))
  files.extend(root.glob('*.log'));files.extend(root.glob('*process.json'))
  files.extend(root.glob('*jobs.json'))
  if a.group=='final':
   for name in ['pilot512','sample-pilot512','gate4-pilot512','matched-vjp512','preflight','runtime','target-probe512']:
    if (root/name).exists():files.extend((root/name).rglob('*'))
   files.extend(root.glob('*.json'))
 paths=sorted(set(p for p in files if p.is_file() and not p.is_symlink() and not p.name.endswith('.tmp')))
 target=Path('/tmp')/f'spot512-{a.group}-collected.tgz'
 with tarfile.open(target.with_suffix('.tgz.tmp'),'w:gz',compresslevel=1) as tar:
  for p in paths:tar.add(p,arcname=p.relative_to(root),recursive=False)
 target.with_suffix('.tgz.tmp').replace(target)
 h=hashlib.sha256()
 with target.open('rb') as f:
  for block in iter(lambda:f.read(1024**2),b''):h.update(block)
 print(json.dumps({'archive':str(target),'sha256':h.hexdigest(),'bytes':target.stat().st_size,'files':len(paths),'group':a.group}),flush=True)
if __name__=='__main__':main()
