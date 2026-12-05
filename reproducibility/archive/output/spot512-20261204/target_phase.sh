#!/bin/bash
set -uo pipefail
export HF_HOME=/opt/cs329h/model-cache CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=4 PYTHONUNBUFFERED=1
cd /opt/cs329h/code
# Never overlap GPU computation with the primary training/evaluation process.
while systemctl is-active --quiet spot512-main-phase.service; do
  if [ "$(date -u +%H%M%S)" -ge 195215 ]; then
    echo '{"status":"skipped","reason":"Primary phase left less than the reserved target-test window"}' > /opt/cs329h/results/target-probe512-process.json
    exit 0
  fi
  sleep 5
done
if ! /opt/cs329h/venv/bin/python - <<'PY'
import json
from pathlib import Path
r=Path('/opt/cs329h/results')
try:
 main=json.loads((r/'main512/complete.json').read_text())
 evaluation=json.loads((r/'heldout512/complete.json').read_text())
 roundtrip=json.loads((r/'main512/adapter-roundtrip.json').read_text())
 assert main['variants'][0]['attempted']==32 and evaluation['jobs'][0]['label']=='primary-final' and roundtrip['passed']
except Exception as error:
 (r/'target-probe512-process.json').write_text(json.dumps({'status':'skipped','reason':'Primary completion/reload prerequisite not met','detail':str(error)}))
 raise SystemExit(1)
PY
then exit 0; fi
target_seconds=$(/opt/cs329h/venv/bin/python - <<'PY'
from datetime import datetime,timezone
remaining=int((datetime(2026,12,4,20,5,tzinfo=timezone.utc)-datetime.now(timezone.utc)).total_seconds())
print(min(870,remaining-15) if remaining>=765 else 0)
PY
)
if [ "$target_seconds" -lt 750 ]; then
  echo '{"status":"skipped","reason":"Insufficient time before20:05UTC cutoff"}' > /opt/cs329h/results/target-probe512-process.json
  exit 0
fi
SPOT_TARGET_STATUS=0
timeout --signal=TERM "$((target_seconds+10))" /opt/cs329h/venv/bin/python gpu512_target_probe.py --max-seconds "$target_seconds" > /opt/cs329h/results/target-probe512.log 2>&1 || SPOT_TARGET_STATUS=$?
export SPOT_TARGET_STATUS
/opt/cs329h/venv/bin/python - <<'PY'
import datetime,json,os
from pathlib import Path
Path('/opt/cs329h/results/target-probe512-process.json').write_text(json.dumps({'status':'finished','exit_code':int(os.environ['SPOT_TARGET_STATUS']),'completed_utc':datetime.datetime.now(datetime.timezone.utc).isoformat()}))
PY
