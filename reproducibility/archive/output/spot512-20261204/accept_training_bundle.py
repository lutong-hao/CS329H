"""On the authorized VM, validate the training-only bundle and publish readiness."""
import hashlib,json,tarfile
from pathlib import Path,PurePosixPath
import torch

def sha(path):
 h=hashlib.sha256()
 with Path(path).open('rb') as f:
  for block in iter(lambda:f.read(1024**2),b''):h.update(block)
 return h.hexdigest()

def main():
 archive=Path('/tmp/training-teachers.tgz');receipt=json.loads(Path('/tmp/training-teachers.receipt.json').read_text())
 assert archive.stat().st_size==receipt['bytes'] and sha(archive)==receipt['sha256']
 bank=torch.load('/opt/cs329h/results/spot512/conditioning.pt',map_location='cpu',weights_only=False)
 wanted=[r['prompt_id'] for r in bank['prompts'] if r['split']=='train']
 assert wanted==receipt['prompt_ids'] and len(wanted)==128 and receipt['teacher_images']==3797
 with tarfile.open(archive,'r:gz') as tar:
  members=tar.getmembers();names=set()
  for member in members:
   path=PurePosixPath(member.name)
   assert member.isfile() and not path.is_absolute() and '..' not in path.parts
   assert path.parts[0]=='spot-data' and member.name not in names
   names.add(member.name)
  manifest_bytes=tar.extractfile('spot-data/teacher-manifest.json').read()
  assert hashlib.sha256(manifest_bytes).hexdigest()==receipt['manifest_sha256']
  manifest=json.loads(manifest_bytes);assert [r['prompt_id'] for r in manifest['prompts']]==wanted
  items=[item for row in manifest['prompts'] for item in row['teacher_images']]
  assert len(items)==3797 and all(row['split']=='train' for row in manifest['prompts'])
  assert names=={'spot-data/teacher-manifest.json'}|{'spot-data/'+item['path'] for item in items}
  for member in members:
   destination=Path('/opt/cs329h')/member.name;destination.parent.mkdir(parents=True,exist_ok=True)
   with tar.extractfile(member) as source,destination.open('wb') as target:
    for block in iter(lambda:source.read(1024**2),b''):target.write(block)
 for item in items:assert sha(Path('/opt/cs329h/spot-data')/item['path'])==item['sha256']
 ready=Path('/opt/cs329h/spot-data/train.ready.json');temp=ready.with_suffix('.json.tmp')
 temp.write_text(json.dumps({**receipt,'verification':'Archive SHA, exact training prompt order, expected members, and every extracted JPEG SHA checked'},indent=2)+'\n');temp.replace(ready)
 print(json.dumps({'training_data_ready':True,'prompts':len(wanted),'images':len(items),'sha256':receipt['sha256']}))
if __name__=='__main__':main()
