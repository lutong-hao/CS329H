#!/bin/bash
set -euo pipefail
cd /home/gabrielvisotsky/dpo-ablation
export PYTHONPATH=/mnt/synthetic-archive/home/gabrielvisotsky/overnight64/.venv/lib/python3.11/site-packages:.
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 MKL_CBWR=AVX2
exec > >(tee -a followup.log) 2>&1
while systemctl is-active --quiet cs329h-dpo-ablation.service; do sleep 10; done
test -f complete
python3 run_extra.py
python3 verify_outputs.py
touch verified-complete
