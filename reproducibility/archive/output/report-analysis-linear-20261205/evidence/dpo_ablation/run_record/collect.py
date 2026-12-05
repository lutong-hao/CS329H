from pathlib import Path
import tarfile,json,hashlib
root=Path('/home/gabrielvisotsky/dpo-ablation');out=root/'results'
assert (root/'verified-complete').exists()
verified=json.loads((out/'output-verification.json').read_text());assert verified['status']=='passed' and verified['endpoints_recomputed']==608
archive=Path('/mnt/synthetic-archive/home/gabrielvisotsky/style-reward-rank64-20261128/results')
original=json.loads((archive/'protocol.json').read_text())
checks={name:hashlib.sha256((root/name).read_bytes()).hexdigest()==digest for name,digest in original['source_sha256'].items()}
assert all(checks.values())
(out/'original-source-verification.json').write_text(json.dumps({'status':'passed','original_source_files_verified':len(checks),'files':checks},indent=2)+'\n')
(out/'original-ablation-protocol.json').write_text(json.dumps(original,indent=2)+'\n')
items=[(p,str(p.relative_to(out))) for p in sorted(out.rglob('*.json')) if p.name!='trace.json']
for name in ['run.log','followup.log','run.sh','finish.sh','run_extra.py','verify_outputs.py','collect.py','preflight-native-run.log','data-audit-mkl.log']:
 p=root/name
 if p.exists():items.append((p,'run_record/'+name))
for pattern in ['synthetic/*.py','configs/*style*json','configs/cloud_64d_continue.json','tests/test_dpo.py','tests/test_style_reward_rank.py']:
 for p in sorted(root.glob(pattern)):items.append((p,'run_record/'+str(p.relative_to(root))))
manifest={name:hashlib.sha256(p.read_bytes()).hexdigest() for p,name in items}
manifest_path=root/'compact-manifest.json';manifest_path.write_text(json.dumps(manifest,indent=2)+'\n')
items.append((manifest_path,'compact-manifest.json'))
with tarfile.open(root/'compact-evidence.tar.gz','w:gz') as tar:
 for p,name in items:tar.add(p,arcname=name)
print('COMPACT EVIDENCE READY',len(items),(root/'compact-evidence.tar.gz').stat().st_size,hashlib.sha256((root/'compact-evidence.tar.gz').read_bytes()).hexdigest(),flush=True)
