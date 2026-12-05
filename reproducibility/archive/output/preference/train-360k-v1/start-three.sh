#!/bin/bash
set -euo pipefail
run=/mnt/pickapic360k/train-360k-v1
mountpoint -q /mnt/pickapic360k
test ! -f "$run/finished"
test "$(systemctl is-enabled google-startup-scripts.service || true)" = masked
! systemctl is-active --quiet cs329h-train360k-workers.service
/opt/siglip-attention/env/bin/python - <<'PY'
from pathlib import Path
import json,time,datetime
p=Path('/mnt/pickapic360k/train-360k-v1');c=json.loads((p/'execution-settings.json').read_text());s=json.loads((p/'sweep.json').read_text());proof=json.loads((p/'smoke-passed.json').read_text())
assert c['native_runtime_hours']==88 and c['workers']==3 and c['estimated_maximum_compute_usd']<40
assert len(s['trials'])==3 and s['epochs']==8
assert len(proof['trials'])==3 and all(t['exact_resume'] for t in proof['trials'])
assert s['trials'][-1]['dropout']==.2 and s['trials'][-1]['weight_decay']==.1
boot=time.time()-float(Path('/proc/uptime').read_text().split()[0]);deadline=boot+88*3600-600
assert deadline-time.time()>87*3600
(p/'deadline').write_text(str(deadline)+'\n')
print(json.dumps(dict(deadline=deadline,deadline_utc=datetime.datetime.fromtimestamp(deadline,datetime.timezone.utc).isoformat(),workers=c['workers'],trials=[t['name'] for t in s['trials']])),flush=True)
PY
sudo systemd-run --unit=cs329h-train360k --collect \
 --property=RuntimeMaxSec=316800 --property=TimeoutStopSec=300 \
 --property=StandardOutput=append:"$run/launcher.log" --property=StandardError=append:"$run/launcher.log" \
 /bin/bash "$run/code-v2-regularized/run_expanded_training.sh"
