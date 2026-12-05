#!/bin/bash
set -uo pipefail
export HF_HOME=/opt/cs329h/model-cache CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=4 PYTHONUNBUFFERED=1
cd /opt/cs329h/code
while systemctl is-active --quiet spot512-main-phase.service || systemctl is-active --quiet spot512-target-phase.service; do
  if [ "$(date -u +%H%M%S)" -ge 200145 ]; then
    echo '{"status":"skipped","reason":"Insufficient reserved time for trained-checkpoint derivative check"}' > /opt/cs329h/results/late-gradient-process.json
    exit 0
  fi
  sleep 5
done
late_seconds=$(/opt/cs329h/venv/bin/python - <<'PY'
import json
from datetime import datetime,timezone
from pathlib import Path
r=Path('/opt/cs329h/results');remaining=int((datetime(2026,12,4,20,5,tzinfo=timezone.utc)-datetime.now(timezone.utc)).total_seconds())
ready=(r/'heldout512/complete.json').exists() and (r/'main512/gated_local/checkpoint.pt').exists()
print(min(240,remaining-15) if ready and remaining>=195 else 0)
PY
)
if [ "$late_seconds" -lt 180 ]; then
  echo '{"status":"skipped","reason":"Evaluation prerequisite or reserved time unavailable"}' > /opt/cs329h/results/late-gradient-process.json
  exit 0
fi
SPOT_LATE_STATUS=0
timeout --signal=TERM "$((late_seconds+10))" /opt/cs329h/venv/bin/python gpu512_late_gradient.py --checkpoint /opt/cs329h/results/main512/gated_local/checkpoint.pt --geometry /opt/cs329h/results/main512/geometry.pt --output /opt/cs329h/results/main512/late-gradient.json --max-seconds "$late_seconds" > /opt/cs329h/results/late-gradient.log 2>&1 || SPOT_LATE_STATUS=$?
export SPOT_LATE_STATUS
/opt/cs329h/venv/bin/python - <<'PY'
import datetime,json,os
from pathlib import Path
Path('/opt/cs329h/results/late-gradient-process.json').write_text(json.dumps({'status':'finished','exit_code':int(os.environ['SPOT_LATE_STATUS']),'completed_utc':datetime.datetime.now(datetime.timezone.utc).isoformat()}))
PY
