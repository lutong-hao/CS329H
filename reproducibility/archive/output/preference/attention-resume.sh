#!/bin/bash
set -euo pipefail
umask 022
mkdir -p /opt/siglip-attention
cd /opt/siglip-attention
exec > >(tee -a job.log /dev/ttyS0) 2>&1
exec 9>job.lock
flock -n 9 || exit 0
finish() {
    code=$?
    trap - EXIT
    echo "$code" > exit-code
    echo "ATTENTION_JOB_EXIT $code at $(date -u)"
    sync
    if [[ $code != 0 ]]; then sleep 300; fi
    systemctl --no-block poweroff
}
trap finish EXIT
[[ ! -e success ]] || exit 0
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 PIP_NO_CACHE_DIR=1
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
export ATTENTION_EXTRACTION_THREADS=4
export DEBIAN_FRONTEND=noninteractive HF_HUB_DISABLE_TELEMETRY=1
echo "Starting independent cross-attention experiment at $(date -u)"
export PATH="$PWD/env/bin:$PATH"
echo "Resuming cached attention run at $(date -u)"
python attention.py
tar czf attention-checkpoints.tgz.tmp attention-results/{attention-best.pt,report.json} attention-results/*-curve.json attention-results/*-test.jsonl attention-results/*-validation.jsonl attention-pilot/{attention-best.pt,report.json,attention-curve.json} overnight-data/manifest.jsonl environment.txt job.log
mv attention-checkpoints.tgz.tmp attention-checkpoints.tgz
touch success
