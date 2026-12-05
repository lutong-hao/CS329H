#!/bin/bash
set -uo pipefail
export HF_HOME=/opt/cs329h/model-cache CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=4 PYTHONUNBUFFERED=1
cd /opt/cs329h/code
run_status=0
/opt/cs329h/venv/bin/python gpu512_train.py --output /opt/cs329h/results/gate4-pilot512 --prompts 4 --samples 16 --variants gated4_local --learning-rate 0.0001 --check-gradient --max-seconds 2000 > /opt/cs329h/results/gate4-pilot512.log 2>&1 || run_status=$?
# A fresh transient unit is needed: stopped transient units are garbage-collected.
systemd-run --unit=spot512-cache-v3 --property=WorkingDirectory=/opt/cs329h/code --setenv=HF_HOME=/opt/cs329h/model-cache --setenv=CUBLAS_WORKSPACE_CONFIG=:4096:8 --setenv=OMP_NUM_THREADS=4 --setenv=PYTHONUNBUFFERED=1 /bin/bash -c 'exec /opt/cs329h/venv/bin/python gpu512_cache.py > /opt/cs329h/results/cache-v3.log 2>&1'
exit "$run_status"
