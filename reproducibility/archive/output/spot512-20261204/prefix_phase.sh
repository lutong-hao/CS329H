#!/bin/bash
set -uo pipefail
while systemctl is-active --quiet spot512-sample; do sleep 5; done
systemctl stop spot512-cache-v4 || true
export HF_HOME=/opt/cs329h/model-cache CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=4 PYTHONUNBUFFERED=1
cd /opt/cs329h/code
timeout --signal=TERM 5m /opt/cs329h/venv/bin/python gpu512_prefix_benchmark.py > /opt/cs329h/results/prefix-benchmark.log 2>&1 || true
timeout --signal=TERM 3m /opt/cs329h/venv/bin/python gpu512_roundtrip.py --directory /opt/cs329h/results/sample-pilot512/gated_local --output /opt/cs329h/results/sample-pilot512/adapter-roundtrip.json > /opt/cs329h/results/adapter-roundtrip.log 2>&1 || true
systemd-run --unit=spot512-cache-v5 --property=WorkingDirectory=/opt/cs329h/code --setenv=HF_HOME=/opt/cs329h/model-cache --setenv=CUBLAS_WORKSPACE_CONFIG=:4096:8 --setenv=OMP_NUM_THREADS=4 --setenv=PYTHONUNBUFFERED=1 /bin/bash -c 'exec /opt/cs329h/venv/bin/python gpu512_cache.py > /opt/cs329h/results/cache-v5.log 2>&1'
