#!/bin/bash
set -u
cd /opt/cs329h/code
export HF_HOME=/opt/cs329h/model-cache HF_HUB_DISABLE_TELEMETRY=1 CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=4 PYTHONUNBUFFERED=1
while pgrep -f '^/opt/cs329h/venv/bin/python gpu_root_cause.py' >/dev/null; do sleep 10; done
for name in gpu_precision_control gpu_cfg_transfer gpu_adam_trust_control; do
  for i in $(seq 1 60); do test -f "$name.py" && break; sleep 10; done
  timeout --signal=TERM 25m /opt/cs329h/venv/bin/python "$name.py" > "/opt/cs329h/results/$name.log" 2>&1
  echo "$name $?" >> /opt/cs329h/results/task-exit-codes.txt
done
touch /opt/cs329h/results/all.finished
