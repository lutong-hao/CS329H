from pathlib import Path
import tarfile,json,hashlib
root=Path('/home/gabrielvisotsky/fidelity-audit');out=root/'results'
assert (root/'verified-complete').exists()
assert json.loads((out/'run-complete.json').read_text())['status']=='completed'
rows=json.loads((out/'metrics.json').read_text())['rows'];assert len(rows)==304
checks=[json.loads(f.read_text()) for f in out.glob('styles*/seed*/verification.json')]
assert len(checks)==8 and sum(x['endpoints_recomputed'] for x in checks)==304
items=[(p,str(p.relative_to(out))) for p in sorted(out.rglob('*.json')) if p.name!='trace.json']
for name in ['run.log','run.sh','collect.py','code-manifest.json','started-utc','finished-utc','exit-code']:
 p=root/name
 if p.exists():items.append((p,'run_record/'+name))
for pattern in ['synthetic/*.py','configs/*.json','tests/*.py']:
 for p in sorted(root.glob(pattern)):items.append((p,'run_record/'+str(p.relative_to(root))))
manifest={name:hashlib.sha256(p.read_bytes()).hexdigest() for p,name in items}
p=root/'compact-manifest.json';p.write_text(json.dumps(manifest,indent=2)+'\n');items.append((p,p.name))
with tarfile.open(root/'compact-evidence.tar.gz','w:gz') as tar:
 for p,name in items:tar.add(p,arcname=name)
print('COMPACT READY',len(items),(root/'compact-evidence.tar.gz').stat().st_size,hashlib.sha256((root/'compact-evidence.tar.gz').read_bytes()).hexdigest())
