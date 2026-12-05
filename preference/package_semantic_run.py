"""Package final control artifacts and a hash manifest for the entire completed run."""
import hashlib
import json
from pathlib import Path
import shutil
import sys
import tarfile

run=Path(sys.argv[1]);source=Path(sys.argv[2]);archive=Path(sys.argv[3])
assert (run/'exit-code').read_text().strip()=='0'
assert (run/'full/success').is_file() and (run/'smoke/success').is_file()
shutil.copyfile(run.with_suffix('.log'),run/'main.log')
shutil.copyfile('/tmp/cs329h-semantic-expanded-20261128.tgz',run/'executed-source.tgz')
extra=run/'supplementary-source';extra.mkdir(exist_ok=True)
for name in ['semantic_paraphrase_check.py','semantic_random_controls.py','screen_semantic_examples.py']:
    shutil.copyfile(source/'preference'/name,extra/name)
files=sorted(p for p in run.rglob('*') if p.is_file() and p.name!='artifact-sha256.json')
hashes={str(p.relative_to(run)):hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
manifest=run/'artifact-sha256.json';manifest.write_text(json.dumps(hashes,indent=2)+'\n')
# Trained artifacts already transferred and inspected; their hashes remain in
# the complete manifest. Transfer newly produced control/results and receipts.
selected=[p for p in files if p.relative_to(run).parts[0]!='full' or p.name.startswith('pickscore') or p.name=='success']
with tarfile.open(archive,'w:gz') as tf:
    for p in selected+[manifest]:tf.add(p,arcname=str(p.relative_to(run)))
print(json.dumps(dict(archive=str(archive),bytes=archive.stat().st_size,files_verified=len(hashes),transferred_files=len(selected)+1,sha256=hashlib.sha256(archive.read_bytes()).hexdigest())))
