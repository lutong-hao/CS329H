#!/bin/bash
set -euo pipefail
cd /opt/cs329h/code
export HF_HOME=/opt/cs329h/model-cache
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export OMP_NUM_THREADS=4
export PYTHONUNBUFFERED=1
limit=1796379612
while ! test -f /opt/cs329h/results/job.finished; do
  if test -f /opt/cs329h/results/ot-comparison/partial.json || test -f /opt/cs329h/results/ot-comparison/resume-partial.json; then exit 1; fi
  if test "$(date +%s)" -ge "$limit"; then exit 2; fi
  sleep 10
done
test -f /opt/cs329h/results/ot-comparison/complete.json
if test "$((limit-$(date +%s)))" -lt 2850; then
  echo insufficient_remaining_runtime > /opt/cs329h/results/followups.skipped
  exit 0
fi
set +e
timeout --signal=TERM --kill-after=30s 1850s /opt/cs329h/venv/bin/python gpu_ot_step_scale.py --max-seconds 1800 > /opt/cs329h/results/ot-step-scale.log 2>&1
echo "$?" > /opt/cs329h/results/ot-step-scale.exit-code
timeout --signal=TERM --kill-after=30s 950s /opt/cs329h/venv/bin/python gpu_ot_sampler_control.py --max-seconds 900 > /opt/cs329h/results/ot-sampler-control.log 2>&1
echo "$?" > /opt/cs329h/results/ot-sampler-control.exit-code
touch /opt/cs329h/results/followups.finished
