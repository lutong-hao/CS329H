#!/bin/bash
set -uo pipefail
export HF_HOME=/opt/cs329h/model-cache CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=4 PYTHONUNBUFFERED=1
cd /opt/cs329h/code
timeout --signal=TERM 6m /opt/cs329h/venv/bin/python gpu512_matched_vjp.py > /opt/cs329h/results/matched-vjp512.log 2>&1 || true
systemd-run --unit=spot512-cache-v7 --property=WorkingDirectory=/opt/cs329h/code --setenv=HF_HOME=/opt/cs329h/model-cache --setenv=CUBLAS_WORKSPACE_CONFIG=:4096:8 --setenv=OMP_NUM_THREADS=4 --setenv=PYTHONUNBUFFERED=1 /bin/bash -c 'exec /opt/cs329h/venv/bin/python gpu512_cache.py --prefix-batch 1 > /opt/cs329h/results/cache-v7.log 2>&1'
