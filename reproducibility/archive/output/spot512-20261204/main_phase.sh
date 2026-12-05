#!/bin/bash
set -uo pipefail
export HF_HOME=/opt/cs329h/model-cache CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=4 PYTHONUNBUFFERED=1
cd /opt/cs329h/code
while systemctl is-active --quiet spot512-cache-v7; do sleep 10; done
if ! test -f /opt/cs329h/results/spot512/cache.complete.json; then
  echo 'Broad original-student cache is incomplete; training was not launched.' > /opt/cs329h/results/main512-guard-failure.txt
  exit 1
fi
while ! test -f /opt/cs329h/spot-data/train.ready.json; do
  if [ "$(date -u +%H%M)" -ge 1940 ]; then exit 2; fi
  sleep 10
done
mkdir -p /opt/cs329h/results/main512/executed
cp gpu512_train.py spot_controls.py resume_utils.py gpu512_evaluate.py gated_sampling.py /opt/cs329h/results/main512/executed/
main_seconds=$(/opt/cs329h/venv/bin/python - <<'PY'
from datetime import datetime,timezone
deadline=datetime(2026,12,4,19,48,tzinfo=timezone.utc)
print(max(1,int((deadline-datetime.now(timezone.utc)).total_seconds())))
PY
)
SPOT_MAIN_STATUS=0
timeout --signal=TERM "$((main_seconds+30))" /opt/cs329h/venv/bin/python gpu512_train.py --output /opt/cs329h/results/main512 --prompts 128 --samples 16 --batch-prompts 4 --variants gated_local --learning-rate 0.0001 --teacher-encode-batch 8 --max-seconds "$main_seconds" > /opt/cs329h/results/main512.log 2>&1 || SPOT_MAIN_STATUS=$?
export SPOT_MAIN_STATUS
/opt/cs329h/venv/bin/python - <<'PY'
import json,os
from pathlib import Path
Path('/opt/cs329h/results/main512-process.json').write_text(json.dumps({'exit_code':int(os.environ['SPOT_MAIN_STATUS'])}))
jobs=[{'label':'primary-final','path':'/opt/cs329h/results/main512/gated_local/checkpoint.pt','active_steps':2}]
Path('/opt/cs329h/results/primary-eval-jobs.json').write_text(json.dumps(jobs))
PY
if test -f /opt/cs329h/results/main512/gated_local/checkpoint.pt; then
  eval_seconds=$(/opt/cs329h/venv/bin/python - <<'PY'
from datetime import datetime,timezone
deadline=datetime(2026,12,4,20,3,tzinfo=timezone.utc)
print(max(1,min(850,int((deadline-datetime.now(timezone.utc)).total_seconds()))))
PY
)
  timeout --signal=TERM "$((eval_seconds+15))" /opt/cs329h/venv/bin/python gpu512_evaluate.py --checkpoints /opt/cs329h/results/primary-eval-jobs.json --output /opt/cs329h/results/heldout512 --max-seconds "$eval_seconds" > /opt/cs329h/results/heldout512.log 2>&1 || true
fi
if test -f /opt/cs329h/results/main512/gated_local/adapter/inference-policy.json; then
  timeout --signal=TERM 2m /opt/cs329h/venv/bin/python gpu512_roundtrip.py --directory /opt/cs329h/results/main512/gated_local --output /opt/cs329h/results/main512/adapter-roundtrip.json > /opt/cs329h/results/main512-roundtrip.log 2>&1 || true
fi
