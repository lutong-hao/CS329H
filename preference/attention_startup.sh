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
# EMBED_CODE
apt-get -o Acquire::Retries=3 update -qq
apt-get -o Acquire::Retries=3 install -y --no-install-recommends python3-venv curl ca-certificates
python3 -m venv env
export PATH="$PWD/env/bin:$PATH"
python -m pip install --disable-pip-version-check 'pip==25.2'
python -m pip install --only-binary=:all: --extra-index-url https://download.pytorch.org/whl/cpu 'torch==2.7.1+cpu' 'torchvision==0.22.1+cpu' 'numpy==1.26.4' 'Pillow==11.3.0'
python -m pip install --only-binary=:all: 'transformers==4.57.1' 'sentencepiece==0.2.1' 'protobuf==5.29.5' 'pyarrow==18.1.0' 'scipy==1.15.3'
python -m pip freeze > environment.txt
python prepare.py data
python cpu_overnight.py prepare
mkdir -p model
for file in config.json preprocessor_config.json special_tokens_map.json tokenizer.json tokenizer.model tokenizer_config.json model.safetensors; do
    if [[ ! -s model/$file ]]; then
        curl -fLsS --retry 5 --retry-all-errors --connect-timeout 20 --max-time 900 -o "model/$file.tmp" "https://huggingface.co/google/siglip2-so400m-patch16-384/resolve/dd658faac399427308559e2c3ac1e99cbe43845d/$file"
        mv "model/$file.tmp" "model/$file"
    fi
done
python attention.py
tar czf attention-checkpoints.tgz.tmp attention-results/{attention-best.pt,report.json} attention-results/*-curve.json attention-results/*-test.jsonl attention-results/*-validation.jsonl attention-pilot/{attention-best.pt,report.json,attention-curve.json} overnight-data/manifest.jsonl environment.txt job.log
mv attention-checkpoints.tgz.tmp attention-checkpoints.tgz
touch success
