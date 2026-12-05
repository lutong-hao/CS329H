"""Archive completed geometry reports and record hashes of retained large arrays."""
import hashlib,json,os,tarfile,time
from pathlib import Path

root=Path('/opt/siglip-attention');out=root/'preserved-geometry-20261118'
assert (root/'hpdv3-geometry/success').exists()
out.mkdir(exist_ok=True)
sources=['geometry-analysis','pretrained-geometry','hpdv3-geometry','checkpoint-test','attention-results']
def digest(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
    return h.hexdigest()
large={}
for source in sources:
    for path in (root/source).rglob('gradients.npy'):
        large[str(path.relative_to(root))]=dict(bytes=path.stat().st_size,sha256=digest(path))
target=out/'geometry-results.tgz';stage=target.with_suffix('.tmp')
def select(info):
    parts=Path(info.name).parts
    if info.name.endswith('gradients.npy') or any(p in ['models','vendor','images'] for p in parts):return None
    return info
with tarfile.open(stage,'w:gz') as tar:
    for source in sources:tar.add(root/source,arcname=source,filter=select)
    for filename in ['attention.py','attention_geometry.py','pretrained_geometry.py','run_hpdv3_geometry.py','prepare_hpdv3_geometry.py','environment.txt']:
        if (root/filename).exists():tar.add(root/filename,arcname='code/'+filename)
stage.replace(target)
with tarfile.open(target) as tar:
    names=tar.getnames()
    assert 'hpdv3-geometry/results/attention-tokens/dataset-comparison.json' in names
    assert 'hpdv3-geometry/results/pickscore-tokens/dataset-comparison.json' in names
    assert 'geometry-analysis/source-best.pt' in names
manifest=dict(created_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),
    archive=str(target),archive_sha256=digest(target),archive_bytes=target.stat().st_size,
    retained_gradient_arrays=large,source_directories=sources,
    protection='New training runs unprivileged with /opt/siglip-attention read-only except its separate large-attention-v1 directory')
(out/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
(out/'success').touch()
print('GEOMETRY_PRESERVED',json.dumps(manifest),flush=True)
