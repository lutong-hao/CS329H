from pathlib import Path
import hashlib,json,tarfile,io
root=Path('/home/gabrielvisotsky/subspace-repeat-20261205');out=root/'output/report-analysis-linear-20261205/evidence'
files={};count=0
for p in sorted((out/'repeated_folds').glob('*.json')):
 d=json.loads(p.read_text())
 if d['status']=='completed' and p.with_suffix('.npz').exists():
  for q in [p,p.with_suffix('.npz')]:files['evidence/'+str(q.relative_to(out))]=q
  count+=1
for name in ['coverage_prompt_clean.json','linear_heads_repeated.json','linear_heads_repeated_prompt_metrics.npz']:
 p=out/name
 if p.exists() and (name.startswith('coverage') or (root/'clean-complete').exists()):files['evidence/'+name]=p
for name in ['clean-run.log','coverage.log','clean-exit-code','coverage-exit-code']:
 p=root/name
 if p.exists():files['run/'+name]=p
for name in ['repeat_subspace_linear_heads.py','clean_subspace_coverage.py']:
 files['run/'+name]=root/'preference'/name
content={n:p.read_bytes() for n,p in files.items()}
manifest={'completed_folds':count,'finished':(root/'clean-complete').exists(),'sha256':{n:hashlib.sha256(data).hexdigest() for n,data in content.items()}}
(root/'snapshot-manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
with tarfile.open(root/'results-snapshot.tar.gz','w:gz') as tar:
 for name,data in content.items():
  info=tarfile.TarInfo(name);info.size=len(data);tar.addfile(info,io.BytesIO(data))
 tar.add(root/'snapshot-manifest.json',arcname='manifest.json')
print('Snapshot:',count,'completed folds; finished:',manifest['finished'],flush=True)
