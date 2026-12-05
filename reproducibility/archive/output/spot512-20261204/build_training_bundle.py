"""Snapshot and verify all128 complete training banks without waiting for dev images."""
import hashlib,io,json,tarfile
from pathlib import Path,PurePosixPath
HERE=Path(__file__).resolve().parent
def main():
 selection=json.loads((HERE/'selection.json').read_text());source=json.loads((HERE/'data/teacher-manifest.json').read_text())
 wanted=selection['train_ids'];by_id={r['prompt_id']:r for r in source['prompts'] if r['split']=='train'}
 assert set(wanted)<=set(by_id),'Training teacher download still incomplete'
 rows=[by_id[p] for p in wanted];images=[item for r in rows for item in r['teacher_images']]
 assert len(rows)==128 and len(images)==3797
 manifest={**source,'prompts':rows,'images':len(images),'complete':True,'scope':'Training-only snapshot for128 prompts; remaining development-image download is independent'}
 blob=(json.dumps(manifest,indent=2)+'\n').encode();target=HERE/'training-teachers.tgz';temp=target.with_suffix('.tgz.tmp')
 with tarfile.open(temp,'w:gz',compresslevel=1) as tar:
  info=tarfile.TarInfo('spot-data/teacher-manifest.json');info.size=len(blob);info.mode=0o644;tar.addfile(info,io.BytesIO(blob))
  for item in images:
   rel=PurePosixPath(item['path']);assert not rel.is_absolute() and '..' not in rel.parts
   path=HERE/'data'/item['path'];assert hashlib.sha256(path.read_bytes()).hexdigest()==item['sha256']
   tar.add(path,arcname='spot-data/'+item['path'],recursive=False)
 temp.replace(target)
 hasher=hashlib.sha256()
 with target.open('rb') as stream:
  for chunk in iter(lambda:stream.read(1024**2),b''):hasher.update(chunk)
 digest=hasher.hexdigest()
 receipt={'archive':target.name,'sha256':digest,'bytes':target.stat().st_size,'teacher_images':len(images),'training_prompts':len(rows),
     'manifest_sha256':hashlib.sha256(blob).hexdigest(),'prompt_ids':wanted}
 (HERE/'training-teachers.receipt.json').write_text(json.dumps(receipt,indent=2)+'\n');print(json.dumps({k:v for k,v in receipt.items() if k!='prompt_ids'}))
if __name__=='__main__':main()
