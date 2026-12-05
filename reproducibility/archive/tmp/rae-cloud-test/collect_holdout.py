"""Collect the shared holdout and cloud predictions while Rae's local heads score."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
import time

root=Path.cwd()
stage=root/'tmp/rae-cloud-test'
runtime=stage/'local-runtime'
out=root/'output/preference/shared-judge-holdout'
out.mkdir(exist_ok=True)
gcloud=str(stage/'google-cloud-sdk/bin/gcloud')
vm='cs329h-siglip-attention-d'
target='gabrielvisotsky@'+vm
remote='/home/gabrielvisotsky/rae-shared-holdout-20261205'
flags=['--project=project-d7740101-852d-4c59-87c','--zone=us-east1-d','--quiet']
env=dict(os.environ,CLOUDSDK_PYTHON='/Users/gabrielvisotsky/.cache/codex-runtimes/codex-primary-runtime/dependencies/python/bin/python3')

def compute(cmd,*arg,**kwargs):
    return subprocess.run([gcloud,'compute',*cmd,*arg,*flags],env=env,**kwargs)

def get(source,dest):
    temporary=dest.with_suffix(dest.suffix+'.partial')
    compute(['scp'],target+':'+remote+'/'+source,str(temporary),check=True)
    temporary.replace(dest)

def publish_holdout():
    for name in ('manifest.jsonl','selection.json'):
        get('holdout/'+name,out/name)
    get('prep.log',out/'preparation.log')
    for name in ('candidate-provenance.json',):
        shutil.copy2(stage/name,out/name)
    tar=runtime/'holdout-images.tar'
    get('holdout/images.tar',tar)
    target_root=runtime/'holdout'
    target_root.mkdir(exist_ok=True)
    manifest=[json.loads(line) for line in (out/'manifest.jsonl').read_text().splitlines()]
    expected={r[key] for r in manifest for key in ('path_a','path_b')}
    with tarfile.open(tar) as archive:
        assert {m.name for m in archive.getmembers()}==expected
        for member in archive.getmembers():
            path=Path(member.name)
            assert member.isfile() and path.parent==Path('images') and len(path.stem)==64 and path.suffix=='.jpg'
            file=target_root/path
            file.parent.mkdir(exist_ok=True)
            with archive.extractfile(member) as source, file.open('wb') as output:
                shutil.copyfileobj(source,output)
    tar.unlink()
    print('COLLECTED_HOLDOUT',len(manifest),flush=True)
    return target_root

def start_rae(target_root):
    options=dict(os.environ,PYTHONDONTWRITEBYTECODE='1',PYTHONPATH=str(runtime/'libs'),HF_HOME=str(runtime/'hf-cache'),
                 HF_HUB_OFFLINE='1',RAE_CLIP_CACHE=str(runtime/'clip-cache'),PYTORCH_ENABLE_MPS_FALLBACK='1')
    with (out/'rae.log').open('w') as stream:
        return subprocess.Popen([sys.executable,'-u',str(stage/'score_shared_rae.py'),'--holdout',str(out),
                                 '--images-dir',str(target_root)],env=options,stdout=stream,stderr=subprocess.STDOUT)

states={}
prior={}
local=None
images=None
collected=set()
cloud_stopped=False
deadline=time.monotonic()+55*60
command='cd '+remote+' || exit 1; for run in prep frozen lora; do if test -f "$run.exit"; then printf "%s_EXIT " "$run"; cat "$run.exit"; fi; if test -f "$run.log"; then printf "%s_LOG " "$run"; tail -1 "$run.log"; fi; done'
while time.monotonic()<deadline:
    if not cloud_stopped:
        status=compute(['ssh'],target,'--ssh-flag=-o ConnectTimeout=7','--command',command,
                       capture_output=True,text=True,timeout=40)
        if status.returncode:
            print(status.stderr[-1400:],flush=True)
        for line in status.stdout.splitlines():
            key,_,value=line.partition(' ')
            if key not in {n+s for n in ('prep','frozen','lora') for s in ('_EXIT','_LOG')}:
                continue
            if prior.get(key)!=value:
                print(line,flush=True)
                prior[key]=value
            if key.endswith('_EXIT'):
                states[key[:-5]]=int(value)
        for name,code in states.items():
            if code:
                get(name+'.log',out/(name+'-failed.log'))
                raise SystemExit(f'{name} failed with status {code}')
        if states.get('prep')==0 and images is None:
            images=publish_holdout()
        for name in ('frozen','lora'):
            if states.get(name)==0 and name not in collected:
                get(name+'/report.json',out/(name+'-report.json'))
                get(name+'/predictions.jsonl',out/(name+'-predictions.jsonl'))
                get(name+'.log',out/(name+'.log'))
                collected.add(name)
                print('COLLECTED',name,flush=True)
        if collected=={'frozen','lora'}:
            compute(['instances','stop'],vm,check=True)
            final=compute(['instances','describe'],vm,'--format=value(status)',capture_output=True,text=True,check=True).stdout.strip()
            assert final=='TERMINATED',final
            cloud_stopped=True
            print('VM_STOPPED',flush=True)
    if images is not None and local is None:
        cache=runtime/'clip-cache/models--timm--vit_large_patch14_clip_224.openai/refs/main'
        if cache.exists() and (runtime/'libs/open_clip').exists():
            local=start_rae(images)
    if local is not None:
        code=local.poll()
        log=(out/'rae.log').read_text().splitlines()
        signal=log[-1] if log else ''
        if signal and prior.get('rae')!=signal:
            print('rae_LOG',signal,flush=True)
            prior['rae']=signal
        if code is not None and code:
            raise SystemExit('Rae scoring failed, see rae.log')
        if cloud_stopped and code==0:
            print('ALL_SCORES_COLLECTED',flush=True)
            break
    time.sleep(35)
else:
    raise SystemExit('Holdout status watcher reached its deadline')
