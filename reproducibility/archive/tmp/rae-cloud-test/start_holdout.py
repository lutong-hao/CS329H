import os
from pathlib import Path
import shlex
import subprocess
import time

root=Path.cwd()
stage=root/'tmp/rae-cloud-test'
gcloud=str(stage/'google-cloud-sdk/bin/gcloud')
vm='cs329h-siglip-attention-d'
target='gabrielvisotsky@'+vm
remote='/home/gabrielvisotsky/rae-shared-holdout-20261205'
flags=['--project=project-d7740101-852d-4c59-87c','--zone=us-east1-d','--quiet']
env=dict(os.environ,CLOUDSDK_PYTHON='/Users/gabrielvisotsky/.cache/codex-runtimes/codex-primary-runtime/dependencies/python/bin/python3')

def compute(cmd,*arg,**kwargs):
    return subprocess.run([gcloud,'compute',*cmd,*arg,*flags],env=env,**kwargs)

def ssh(command,**kwargs):
    return compute(['ssh'],target,'--ssh-flag=-o ConnectTimeout=8','--command',command,**kwargs)

status=compute(['instances','describe'],vm,'--format=value(status)',capture_output=True,text=True,check=True).stdout.strip()
if status=='TERMINATED':
    compute(['instances','start'],vm,check=True)
elif status!='RUNNING':
    raise RuntimeError(status)
for n in range(8):
    result=ssh('mkdir -p '+remote+' && df -BG '+remote,capture_output=True,text=True)
    if result.returncode==0:
        print(result.stdout,flush=True)
        break
    if n==7:
        raise RuntimeError(result.stderr)
    time.sleep(6)
files=[stage/x for x in ['prepare_holdout.py','score_shared_cloud.py','holdout-candidates.jsonl.gz','candidate-provenance.json','checkpoint-spec.json','lora-spec.json']]
files += [root/x for x in ['output/preference/pickapic-v2-validation/score_validation_unique.py','preference/attention_large.py','preference/siglip_lora.py']]
compute(['scp'],*map(str,files),target+':'+remote+'/',check=True)
parts=[
    'cd '+remote+' || exit 1',
    'rm -f prep.exit frozen.exit lora.exit',
    'export PYTHONPATH=/opt/siglip-attention',
    'p=/opt/siglip-attention/env/bin/python',
    '$p -u prepare_holdout.py > prep.log 2>&1; result=$?; printf "%s\\n" "$result" > prep.exit; test "$result" = 0 || exit "$result"',
    '$p -u score_shared_cloud.py --spec checkpoint-spec.json --out frozen > frozen.log 2>&1; result=$?; printf "%s\\n" "$result" > frozen.exit; test "$result" = 0 || exit "$result"',
    '$p -u score_shared_cloud.py --spec lora-spec.json --out lora > lora.log 2>&1; result=$?; printf "%s\\n" "$result" > lora.exit; exit "$result"',
]
command='nohup bash -c '+shlex.quote('\n'.join(parts))+' </dev/null >/dev/null 2>&1 &'
ssh(command,check=True)
print('Started shared-holdout preparation and archived-checkpoint scoring.',flush=True)
