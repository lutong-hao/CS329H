#!/bin/bash
set -euo pipefail
cd /opt/cs329h/code
export HF_HOME=/opt/cs329h/model-cache
export HF_HUB_DISABLE_TELEMETRY=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export OMP_NUM_THREADS=4
export PYTHONUNBUFFERED=1
# Keep a single model process resident. The observed DPO PID is task-owned.
for i in $(seq 1 540); do
  if ! kill -0 3064 2>/dev/null; then break; fi
  sleep 10
done
if kill -0 3064 2>/dev/null; then echo 'DPO still active; skipping followups'; exit 1; fi
timeout 15m /opt/cs329h/venv/bin/python gpu_fine_difference.py > /opt/cs329h/results/fine-difference.log 2>&1
timeout 15m /opt/cs329h/venv/bin/python gpu_guidance_control.py > /opt/cs329h/results/guidance-control.log 2>&1
touch /opt/cs329h/results/followups.finished
