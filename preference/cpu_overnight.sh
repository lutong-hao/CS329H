#!/bin/bash
set -euo pipefail
cd /opt/siglip-cpu
mkdir -p overnight-results
exec > >(tee -a overnight-results/job.log /dev/ttyS0) 2>&1
exec 8>overnight-results/job.lock
flock -n 8
[[ ! -e overnight-results/success ]] || exit 0
trap 'echo "$?" > overnight-results/exit-code; sync' EXIT
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
export TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1
echo "Starting 18k SigLIP2 CPU training at $(date -u)"
env/bin/python overnight-code/cpu_overnight.py train
tar czf overnight-checkpoints.tgz.tmp overnight-data/manifest.jsonl overnight-results/report.json overnight-results/*-curve.json overnight-results/*-test.jsonl overnight-results/*-validation.jsonl overnight-results/{linear,mlp,mlp-wide}.pt overnight-results/job.log environment.txt
mv overnight-checkpoints.tgz.tmp overnight-checkpoints.tgz
touch overnight-results/success
if [[ -e overnight-results/collector-waiting ]]; then
    for tick in {1..60}; do
        [[ ! -e overnight-results/collected ]] || break
        sleep 1
    done
fi
