#!/bin/bash
# A one-shot full-data job on the existing CPU pilot disk.
set -euo pipefail
cd /opt/siglip-cpu
mkdir -p full-results
exec > >(tee -a full-results/job.log /dev/ttyS0) 2>&1
exec 8>full-results/job.lock
flock -n 8 || exit 1
finish() {
    status=$?
    echo "$status" > full-results/exit-code
    echo "Full SigLIP2 job exited $status at $(date -u)"
    sync
}
trap finish EXIT
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
export TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1
echo "Starting full CPU training job at $(date -u)"
env/bin/python full-code/cpu_full.py
tar czf full-checkpoints.tgz full-results/report.json full-results/*-curve.json full-results/*-test.jsonl full-results/*-validation.jsonl full-results/linear.pt full-results/mlp.pt full-results/job.log data/manifest.jsonl environment.txt
touch full-results/success
# If a collector is connected, allow it to verify the copy before poweroff.
for tick in $(seq 1 90); do
    [[ -e full-results/collector-waiting && ! -e full-results/collected ]] || break
    sleep 1
done
