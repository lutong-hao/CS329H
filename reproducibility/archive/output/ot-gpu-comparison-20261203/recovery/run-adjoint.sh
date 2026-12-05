#!/bin/bash
set -euo pipefail
limit=1796379612
while ! test -f /opt/cs329h/results/followups.finished; do
  if test -f /opt/cs329h/results/ot-comparison/partial.json || test -f /opt/cs329h/results/ot-comparison/resume-partial.json || test -f /opt/cs329h/results/followups.skipped; then exit 1; fi
  if test "$(date +%s)" -ge "$limit"; then exit 2; fi
  sleep 10
done
if test "$((limit-$(date +%s)))" -lt 400; then exit 3; fi
cd /opt/cs329h/code
export HF_HOME=/opt/cs329h/model-cache
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export OMP_NUM_THREADS=4
export PYTHONUNBUFFERED=1
set +e
timeout --signal=TERM --kill-after=30s 350s /opt/cs329h/venv/bin/python gpu_ot_adjoint_trace.py --max-seconds 300 > /opt/cs329h/results/ot-adjoint-trace.log 2>&1
echo "$?" > /opt/cs329h/results/ot-adjoint-trace.exit-code
touch /opt/cs329h/results/adjoint.finished
