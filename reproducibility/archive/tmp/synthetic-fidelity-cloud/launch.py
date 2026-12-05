import time
from cloud import *
remote='/home/gabrielvisotsky/fidelity-audit'
for i in range(8):
 try:
  print(ssh('sudo mkdir -p /mnt/synthetic-archive && sudo mount -o ro,noload /dev/disk/by-id/google-synthetic-archive-part1 /mnt/synthetic-archive && mkdir -p '+remote),flush=True)
  break
 except Exception:
  if i==7: raise
  time.sleep(5)
print(call(['compute','scp','--tunnel-through-iap',str(STAGE/'code.tar.gz'),'gabrielvisotsky@'+VM+':'+remote+'/','--zone='+ZONE]),flush=True)
print(ssh('cd '+remote+' && tar xzf code.tar.gz && sudo systemd-run --unit=cs329h-fidelity --uid=gabrielvisotsky --working-directory='+remote+' /bin/bash '+remote+'/run.sh'),flush=True)
print('REMOTE EXPERIMENT STARTED',flush=True)
