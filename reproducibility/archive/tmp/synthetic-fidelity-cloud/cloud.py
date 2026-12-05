import os,subprocess,json
from pathlib import Path
ROOT=Path('/Users/gabrielvisotsky/CS329H')
STAGE=ROOT/'tmp/synthetic-fidelity-cloud'
GCLOUD=ROOT/'tmp/rae-cloud-test/google-cloud-sdk/bin/gcloud'
ENV=dict(os.environ,CLOUDSDK_PYTHON='/Users/gabrielvisotsky/.cache/codex-runtimes/codex-primary-runtime/dependencies/python/bin/python3')
PROJECT='project-d7740101-852d-4c59-87c'; ZONE='us-east1-b'; VM='cs329h-fidelity-20261205'; DISK='cs329h-fidelity-input-20261205'; SNAP='cs329h-fidelity-input-20261205'
def call(args,record=None):
 p=subprocess.run([str(GCLOUD),*args,'--project='+PROJECT,'--quiet'],env=ENV,text=True,stdout=subprocess.PIPE,stderr=subprocess.PIPE)
 if record: (STAGE/record).write_text(p.stdout)
 if p.returncode: print(p.stderr,flush=True); raise RuntimeError(args)
 return p.stdout

def ssh(cmd):
 return call(['compute','ssh','gabrielvisotsky@'+VM,'--zone='+ZONE,'--tunnel-through-iap','--ssh-flag=-o ConnectTimeout=10','--command',cmd])
if __name__=='__main__':
 print('Snapshotting stopped archive',flush=True)
 call(['compute','disks','snapshot','cs329h-ot-overnight','--zone='+ZONE,'--snapshot-names='+SNAP,'--format=json'],'input-snapshot.json')
 print('Cloning input disk',flush=True)
 call(['compute','disks','create',DISK,'--zone='+ZONE,'--source-snapshot='+SNAP,'--type=pd-standard','--format=json'],'input-disk.json')
 print('Creating bounded Intel VM',flush=True)
 call(['compute','instances','create',VM,'--zone='+ZONE,'--no-address','--machine-type=n2-standard-16','--min-cpu-platform=Intel Cascade Lake','--image-family=debian-12','--image-project=debian-cloud','--boot-disk-size=30GB','--boot-disk-type=pd-standard','--disk=name='+DISK+',device-name=synthetic-archive,mode=ro,auto-delete=no','--max-run-duration=7200s','--instance-termination-action=STOP','--no-restart-on-failure','--format=json'],'instance.json')
 print('VM created',flush=True)
