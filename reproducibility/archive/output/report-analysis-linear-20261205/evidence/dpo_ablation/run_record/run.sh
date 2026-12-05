#!/bin/bash
set -euo pipefail
TASK_ROOT=/home/gabrielvisotsky/dpo-ablation
ARCHIVE=/mnt/synthetic-archive/home/gabrielvisotsky
cd "$TASK_ROOT"
export PYTHONPATH="$ARCHIVE/overnight64/.venv/lib/python3.11/site-packages:$TASK_ROOT"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 MKL_CBWR=AVX2
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export MPLCONFIGDIR="$TASK_ROOT/mplconfig"
mkdir -p "$MPLCONFIGDIR" results
exec > >(tee -a run.log) 2>&1
finish() {
    status=$?
    printf '%s\n' "$status" > exit-code
    date -u +'%Y-%m-%dT%H:%M:%SZ' > finished-utc
    sync
}
trap finish EXIT
date -u +'%Y-%m-%dT%H:%M:%SZ' > started-utc
python3 -c 'import torch,numpy; print("REMOTE RUNTIME",torch.__version__,numpy.__version__,flush=True)'
python3 -m unittest discover -s tests -p test_dpo.py -v
python3 -m unittest discover -s tests -p test_style_reward_rank.py -v
python3 -m synthetic.dpo_style_ablation --archive "$ARCHIVE/style-reward-rank64-20261128/results" --legacy "$ARCHIVE/overnight64" --out results --config configs/dpo_style_ablation64_20261205.json --preflight
touch preflight-passed
python3 -m synthetic.dpo_style_ablation --archive "$ARCHIVE/style-reward-rank64-20261128/results" --legacy "$ARCHIVE/overnight64" --out results --config configs/dpo_style_ablation64_20261205.json
touch complete
