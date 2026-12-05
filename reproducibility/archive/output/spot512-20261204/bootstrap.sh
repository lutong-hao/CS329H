#!/bin/bash
set -euo pipefail
mkdir -p /opt/cs329h/results
exec > >(tee -a /opt/cs329h/bootstrap.log /dev/ttyS0) 2>&1
for i in $(seq 1 120); do
  if test -f /opt/cs329h/payload.ready; then
    cd /opt/cs329h
    tar -xzf payload.tgz
    tar -xzf teacher-data.tgz
    mv data ot-data
    tar -xzf new-code.tgz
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
    export HF_HOME=/opt/cs329h/model-cache HF_HUB_DISABLE_TELEMETRY=1 CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=4 PYTHONUNBUFFERED=1
    cd code
    nvidia-smi > /opt/cs329h/results/nvidia-smi.txt
    timeout --signal=TERM 40m /opt/cs329h/venv/bin/python gpu512_preflight.py > /opt/cs329h/results/preflight.log 2>&1
    touch /opt/cs329h/results/preflight.finished
    exit 0
  fi
  sleep 10
done
echo 'Payload absent; no experiments started' > /opt/cs329h/results/bootstrap-error.txt
