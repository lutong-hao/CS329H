from pathlib import Path
import tarfile,zipfile,subprocess,sys,os
root=Path('/home/gabrielvisotsky/subspace-repeat-20261205')
if (root/'run.pid').exists():
 try:
  os.kill(int((root/'run.pid').read_text()),0)
  raise SystemExit('Remote run is already active; refusing duplicate launch.')
 except ProcessLookupError:pass
with tarfile.open(root/'payload.tar') as t:
 assert all(not Path(m.name).is_absolute() and '..' not in Path(m.name).parts and m.isfile() for m in t.getmembers())
 t.extractall(root)
for wheel in root.glob('*.whl'):
 with zipfile.ZipFile(wheel) as z:z.extractall(root/'runtime')
print('Prepared cached inputs and numerical libraries.',flush=True)
log=(root/'launcher.log').open('ab')
p=subprocess.Popen(['bash',str(root/'run.sh')],cwd=root,stdin=subprocess.DEVNULL,stdout=log,stderr=log,start_new_session=True)
(root/'run.pid').write_text(str(p.pid)+'\n')
print('Started remote experiment PID',p.pid,flush=True)
