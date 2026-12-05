#!/bin/bash
set -euo pipefail
umask 022
mkdir -p /opt/siglip-cpu
cd /opt/siglip-cpu
exec > >(tee -a job.log /dev/ttyS0) 2>&1
exec 9>job.lock
flock -n 9 || exit 0
finish() {
    code=$?
    trap - EXIT
    echo "$code" > exit-code
    echo "CPU pilot exit $code at $(date -u)"
    sync
    systemctl --no-block poweroff
}
trap finish EXIT
if [[ -e success ]]; then exit 0; fi
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 PIP_NO_CACHE_DIR=1
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
export DEBIAN_FRONTEND=noninteractive HF_HUB_DISABLE_TELEMETRY=1
echo "Starting CPU-only SigLIP2 pilot at $(date -u)"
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
mkdir -p model
for file in config.json preprocessor_config.json special_tokens_map.json tokenizer.json tokenizer.model tokenizer_config.json model.safetensors; do
    if [[ ! -s model/$file ]]; then
        curl -fLsS --retry 5 --retry-all-errors --connect-timeout 20 --max-time 900 -o "model/$file.tmp" "https://huggingface.co/google/siglip2-so400m-patch16-384/resolve/dd658faac399427308559e2c3ac1e99cbe43845d/$file"
        mv "model/$file.tmp" "model/$file"
    fi
done
echo "Starting SigLIP2 CPU feature extraction at $(date -u)"
python cpu_pilot.py data pilot results --model "$PWD/model"
tar czf results.tgz results pilot/manifest.jsonl environment.txt
chmod a+r results.tgz
echo "CPU_REPORT_BEGIN"
cat results/report.json
echo
echo "CPU_REPORT_END"
touch success
