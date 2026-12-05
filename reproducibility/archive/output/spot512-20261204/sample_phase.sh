#!/bin/bash
set -uo pipefail
export HF_HOME=/opt/cs329h/model-cache CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=4 PYTHONUNBUFFERED=1
cd /opt/cs329h/code
run_status=0
/opt/cs329h/venv/bin/python gpu512_cache.py --phase geometry64 --expanded-prompts 4 > /opt/cs329h/results/sample-cache512.log 2>&1 || run_status=$?
if [ "$run_status" -eq 0 ]; then
  /opt/cs329h/venv/bin/python gpu512_train.py --output /opt/cs329h/results/sample-pilot512 --prompts 4 --samples 16 --variants gated_local --learning-rate 0.0001 --check-gradient --compare-sample-counts --compare-always-on-first-step --max-seconds 2400 > /opt/cs329h/results/sample-pilot512.log 2>&1 || run_status=$?
fi
systemd-run --unit=spot512-cache-v4 --property=WorkingDirectory=/opt/cs329h/code --setenv=HF_HOME=/opt/cs329h/model-cache --setenv=CUBLAS_WORKSPACE_CONFIG=:4096:8 --setenv=OMP_NUM_THREADS=4 --setenv=PYTHONUNBUFFERED=1 /bin/bash -c 'exec /opt/cs329h/venv/bin/python gpu512_cache.py > /opt/cs329h/results/cache-v4.log 2>&1'
exit "$run_status"
