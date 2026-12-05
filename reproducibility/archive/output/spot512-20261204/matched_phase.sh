#!/bin/bash
set -uo pipefail
while systemctl is-active --quiet spot512-prefix-phase; do sleep 5; done
systemctl stop spot512-cache-v5 || true
export HF_HOME=/opt/cs329h/model-cache CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=4 PYTHONUNBUFFERED=1
cd /opt/cs329h/code
timeout --signal=TERM 6m /opt/cs329h/venv/bin/python gpu512_matched_vjp.py > /opt/cs329h/results/matched-vjp512.log 2>&1 || true
prefix_batch=$(/opt/cs329h/venv/bin/python - <<'PY'
import json
from pathlib import Path
p=Path('/opt/cs329h/results/prefix-benchmark.json')
chosen=1
if p.exists():
 rows=json.loads(p.read_text())['measurements'];base=next((r for r in rows if r['batch_size']==1 and r['ok']),None)
 if base:
  candidates=[r for r in rows if r['ok'] and r['feature_max_abs_error']<=1e-3 and r['peak_allocated_bytes']<22.5*1024**3 and r['prefix_seconds_per_image']<.85*base['prefix_seconds_per_image']]
  if candidates:chosen=min(candidates,key=lambda r:r['prefix_seconds_per_image'])['batch_size']
print(chosen)
PY
)
echo "Selected frozen-prefix batch size: $prefix_batch"
systemd-run --unit=spot512-cache-v6 --property=WorkingDirectory=/opt/cs329h/code --setenv=HF_HOME=/opt/cs329h/model-cache --setenv=CUBLAS_WORKSPACE_CONFIG=:4096:8 --setenv=OMP_NUM_THREADS=4 --setenv=PYTHONUNBUFFERED=1 /bin/bash -c "exec /opt/cs329h/venv/bin/python gpu512_cache.py --prefix-batch $prefix_batch > /opt/cs329h/results/cache-v6.log 2>&1"
