#!/bin/bash
set -euo pipefail
cd /opt/siglip-cpu
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1
mkdir -p scaled-results
exec > >(tee -a "scaled-results/$1.log" /dev/ttyS0) 2>&1
echo "SCALED $1 started $(date -u)"
if [[ $1 == prepare ]]; then
    export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
fi
env/bin/python scaled-code/cpu_scaled.py "$1"
if [[ $1 == train ]]; then
    tar czf scaled-checkpoints.tgz.tmp scaled-data/manifest.jsonl scaled-results/{report.json,scaled-best.pt,linear.pt,mlp.pt,train.log} scaled-results/*-curve.json scaled-results/*-test.jsonl scaled-results/*-validation.jsonl environment.txt
    mv scaled-checkpoints.tgz.tmp scaled-checkpoints.tgz
fi
touch "scaled-results/$1-success"
sync
echo "SCALED $1 completed $(date -u)"
if [[ $1 == train && -e scaled-results/collector-waiting ]]; then
    for tick in {1..90}; do
        [[ ! -e scaled-results/collected ]] || break
        sleep 1
    done
fi
