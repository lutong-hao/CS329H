#!/bin/bash
set -euo pipefail
limit=1796379612
if ! test -f /opt/cs329h/results/ot-adjoint-trace/complete.json; then exit 1; fi
if ! test -f /opt/cs329h/results/ot-sampler-control/complete.json; then exit 1; fi
if ! test -f /opt/cs329h/results/ot-step-scale/complete.json; then exit 1; fi
if test "$((limit-$(date +%s)))" -lt 1900; then exit 3; fi
cd /opt/cs329h/code
export HF_HOME=/opt/cs329h/model-cache
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export OMP_NUM_THREADS=4
export PYTHONUNBUFFERED=1
set +e
timeout --signal=TERM --kill-after=30s 1860s /opt/cs329h/venv/bin/python gpu_ot_tail_control.py --max-seconds 1800 > /opt/cs329h/results/ot-tail-control.log 2>&1
echo "$?" > /opt/cs329h/results/ot-tail-control.exit-code
touch /opt/cs329h/results/tail.finished
