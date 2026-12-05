#!/bin/bash
set -euo pipefail
cd /opt/siglip-attention
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1 HF_HUB_DISABLE_TELEMETRY=1
finish() {
  code=$?
  echo "$code" > hpdv3-geometry/exit-code
  echo "HPDV3_GEOMETRY_EXIT $code $(date -u)"
  sync
  shutdown -h +5
}
trap finish EXIT
while [[ ! -f hpdv3-geometry/data-complete ]]; do
  systemctl is-active --quiet cs329h-hpdv3-stream.service || { echo DATA_STREAM_FAILED; exit 1; }
  sleep 20
done
env/bin/python run_hpdv3_geometry.py --model attention --smoke
env/bin/python run_hpdv3_geometry.py --model pickscore --smoke
env/bin/python run_hpdv3_geometry.py --model attention
env/bin/python run_hpdv3_geometry.py --model pickscore
touch hpdv3-geometry/success
echo HPDV3_GEOMETRY_COMPLETE
