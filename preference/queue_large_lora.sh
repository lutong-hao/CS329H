#!/bin/bash
set -euo pipefail
cd /opt/siglip-attention
finish() {
  code=$?
  echo "$code" > large-attention-v1/queue-exit-code
  echo "LARGE_QUEUE_EXIT $code $(date -u)"
  sync
  if [[ $code == 0 ]]; then shutdown -h +5; else shutdown -h +10; fi
}
trap finish EXIT
echo "WAITING_FOR_GEOMETRY $(date -u)"
while systemctl is-active --quiet cs329h-hpdv3-geometry.service; do sleep 10; done
[[ -f hpdv3-geometry/success && $(cat hpdv3-geometry/exit-code) == 0 ]]
[[ -f large-attention-v1/ready && -f large-attention-v1/smoke-results/session-report.json ]]
shutdown -c || true
remaining=$(python3 - <<'PY'
from pathlib import Path
import math,time
p=Path('large-attention-v1/deadline')
deadline=float(p.read_text()) if p.exists() else 0
if deadline<=time.time():
    deadline=time.time()+22*3600
    p.write_text(str(deadline))
print(max(1,math.ceil((deadline-time.time())/60)))
PY
)
shutdown -h +"$remaining"
chown gabrielvisotsky:gabrielvisotsky large-attention-v1/deadline
if [[ ! -f preserved-geometry-20261118/success ]]; then
  env/bin/python large-attention-v1/code/preserve_geometry.py
else
  python3 - <<'PY'
import hashlib,json
from pathlib import Path
p=Path('preserved-geometry-20261118')
m=json.loads((p/'manifest.json').read_text());h=hashlib.sha256()
with (p/'geometry-results.tgz').open('rb') as f:
    for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
assert h.hexdigest()==m['archive_sha256']
print('EXISTING_GEOMETRY_ARCHIVE_VERIFIED',flush=True)
PY
fi
[[ -f preserved-geometry-20261118/success ]]
echo "STARTING_JOINT_LORA_TRAINING $(date -u)"
systemd-run --wait --collect --unit=cs329h-large-lora-training \
  --uid=gabrielvisotsky --gid=gabrielvisotsky \
  --property=WorkingDirectory=/opt/siglip-attention/large-attention-v1/code \
  --property=ProtectSystem=strict --property=PrivateTmp=yes \
  --property=ReadOnlyPaths=/opt/siglip-attention \
  --property=ReadWritePaths=/opt/siglip-attention/large-attention-v1 \
  --property=Nice=10 --property=MemoryMax=12G --property=RuntimeMaxSec=78600 \
  --property=StandardOutput=append:/opt/siglip-attention/large-attention-v1/train.log \
  --property=StandardError=append:/opt/siglip-attention/large-attention-v1/train.log \
  /bin/bash /opt/siglip-attention/large-attention-v1/code/run_large_lora.sh
touch large-attention-v1/session-finished
