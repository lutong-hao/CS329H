#!/bin/bash
set -euo pipefail
mkdir -p /opt/cs329h/results
exec > >(tee -a /opt/cs329h/bootstrap.log /dev/ttyS0) 2>&1
date -Is
for i in $(seq 1 120); do
  if test -f /opt/cs329h/payload.ready; then
    cd /opt/cs329h
    tar -xzf payload.tgz
    for candidate in /opt/conda/bin/python /opt/conda/envs/pytorch/bin/python /usr/bin/python3; do
      if test -x "$candidate" && "$candidate" -c 'import torch; assert torch.cuda.is_available()'; then
        if ! "$candidate" -m venv --system-site-packages /opt/cs329h/venv; then
          apt-get update -qq
          DEBIAN_FRONTEND=noninteractive apt-get install -y python3.10-venv
          "$candidate" -m venv --system-site-packages /opt/cs329h/venv
        fi
        break
      fi
    done
    /opt/cs329h/venv/bin/python -m pip install -r code/distillation/requirements.txt > results/install.log 2>&1
    cd code
    export HF_HOME=/opt/cs329h/model-cache
    export HF_HUB_DISABLE_TELEMETRY=1
    export CUBLAS_WORKSPACE_CONFIG=:4096:8
    export OMP_NUM_THREADS=4
    export PYTHONUNBUFFERED=1
    nvidia-smi > /opt/cs329h/results/nvidia-smi.txt
    /opt/cs329h/venv/bin/python -m pip freeze > /opt/cs329h/results/packages.txt
    timeout --signal=TERM 55m /opt/cs329h/venv/bin/python gpu_gradient_probe.py > /opt/cs329h/results/gradient-probe.log 2>&1
    timeout --signal=TERM 95m /opt/cs329h/venv/bin/python gpu_fitting_control.py > /opt/cs329h/results/run.log 2>&1
    touch /opt/cs329h/results/job.finished
    exit 0
  fi
  sleep 10
done
echo 'Payload did not arrive' > /opt/cs329h/results/bootstrap-error.txt
