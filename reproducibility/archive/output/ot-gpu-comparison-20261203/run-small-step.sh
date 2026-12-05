#!/bin/bash
set -euo pipefail
limit=1796379612
test -f /opt/cs329h/results/ot-tail-control/complete.json
test -f /opt/cs329h/results/tail.finished
test -f /opt/cs329h/results/ot-step-scale/complete.json
test "$((limit-$(date +%s)))" -gt 2500
cd /opt/cs329h/code
export HF_HOME=/opt/cs329h/model-cache
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export OMP_NUM_THREADS=4
export PYTHONUNBUFFERED=1
set +e
timeout --signal=TERM --kill-after=30s 2460s /opt/cs329h/venv/bin/python gpu_ot_small_step_control.py --max-seconds 2400 > /opt/cs329h/results/ot-small-step-control.log 2>&1
echo "$?" > /opt/cs329h/results/ot-small-step-control.exit-code
touch /opt/cs329h/results/small-step.finished
