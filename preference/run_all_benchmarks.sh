#!/bin/bash
set -euo pipefail
cd /opt/siglip-attention
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
# A short collection window also stops idle compute if the chat is interrupted.
trap 'shutdown -h +5' EXIT
env/bin/python run_checkpoint_benchmarks.py --batch 16 --threads 4
env/bin/python run_pick_benchmark_references.py --model pickscore
env/bin/python run_pick_benchmark_references.py --model imagereward
touch official-benchmarks/all-success
echo ALL_BENCHMARKS_COMPLETE
