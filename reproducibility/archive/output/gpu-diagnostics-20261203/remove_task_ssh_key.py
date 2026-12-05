"""Remove only this diagnostic's temporary public key, with metadata concurrency protection."""
import json, pathlib, ssl, subprocess, time, urllib.request
project='project-d7740101-852d-4c59-87c'
pub=pathlib.Path('/private/tmp/cs329h-diagnostic-key.pub').read_text().split()[1]
ctx=ssl.create_default_context(cafile='/private/tmp/cs329h-gcloud-capacity-sdk/google-cloud-sdk/lib/third_party/certifi/cacert.pem')
token=subprocess.check_output(['/private/tmp/cs329h-gcloud','auth','print-access-token','--quiet'],text=True).strip()
base='https://compute.googleapis.com/compute/v1/projects/'+project

def api(path='',body=None):
 assert body is None or path=='/setCommonInstanceMetadata'
 req=urllib.request.Request(base+path,data=None if body is None else json.dumps(body).encode(),headers={'Authorization':'Bearer '+token,'Content-Type':'application/json'})
 with urllib.request.urlopen(req,context=ctx,timeout=60) as r:return json.load(r)

metadata=api()['commonInstanceMetadata'];items=[];removed=0
for item in metadata.get('items',[]):
 if item['key'] not in ['ssh-keys','sshKeys']:items.append(item);continue
 lines=item['value'].splitlines();keep=[line for line in lines if pub not in line.split()]
 removed+=len(lines)-len(keep)
 if keep:items.append(dict(key=item['key'],value='\n'.join(keep)))
if not removed:print('Task SSH key already absent.');raise SystemExit(0)
op=api('/setCommonInstanceMetadata',dict(fingerprint=metadata['fingerprint'],items=items))
for attempt in range(25):
 state=api('/global/operations/'+op['name'])
 if state['status']=='DONE':
  if state.get('error'):raise RuntimeError('Metadata cleanup failed: '+str(state['error']))
  print('Removed',removed,'task-owned SSH key entry; other metadata preserved.');break
 time.sleep(2)
else:raise RuntimeError('Metadata cleanup operation still pending: '+op['name'])
