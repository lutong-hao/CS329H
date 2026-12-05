#!/bin/bash
set -euo pipefail
limit=1796379612
test -f /opt/cs329h/results/ot-comparison/complete.json
test -f /opt/cs329h/results/ot-sampler-control/complete.json
test -f /opt/cs329h/results/ot-adjoint-trace/complete.json
test -f /opt/cs329h/results/adjoint.finished
test ! -e /opt/cs329h/results/ot-step-scale-attempt1
test "$((limit-$(date +%s)))" -gt 3800
mv /opt/cs329h/results/ot-step-scale /opt/cs329h/results/ot-step-scale-attempt1
cp /opt/cs329h/code/gpu_ot_step_scale.py /opt/cs329h/results/ot-step-scale-attempt1/script.py
mv /opt/cs329h/results/ot-step-scale.log /opt/cs329h/results/ot-step-scale-attempt1.log
cp /opt/cs329h/gpu_ot_step_scale.fixed.py /opt/cs329h/code/gpu_ot_step_scale.py
cd /opt/cs329h/code
export HF_HOME=/opt/cs329h/model-cache
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export OMP_NUM_THREADS=4
export PYTHONUNBUFFERED=1
set +e
timeout --signal=TERM --kill-after=30s 1860s /opt/cs329h/venv/bin/python gpu_ot_step_scale.py --max-seconds 1800 > /opt/cs329h/results/ot-step-scale.log 2>&1
status=$?
echo "$status" > /opt/cs329h/results/ot-step-scale.exit-code
if test "$status" -ne 0; then touch /opt/cs329h/results/repaired-followups.finished; exit "$status"; fi
bash /opt/cs329h/run-tail.sh
status=$?
touch /opt/cs329h/results/repaired-followups.finished
exit "$status"
