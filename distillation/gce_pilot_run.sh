#!/usr/bin/env bash
# Invoked by the bounded startup wrapper on ONE disposable L4 VM.
set -euo pipefail
cd /opt/pickscore-pilot
export HF_HOME=/opt/pickscore-pilot/hf-cache
export HF_HUB_DISABLE_TELEMETRY=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1
task_python=''
for candidate in /opt/pytorch/bin/python /opt/conda/bin/python /usr/local/bin/python3 /usr/bin/python3; do
  if [[ -x "$candidate" ]] && "$candidate" -c 'import sys, torch; assert sys.version_info >= (3,10); assert torch.cuda.is_available() and torch.cuda.is_bf16_supported()' 2>/dev/null; then
    task_python="$candidate"
    break
  fi
done
test -n "$task_python" || { echo 'No preinstalled compatible CUDA PyTorch; refusing a large runtime installation'; exit 2; }
"$task_python" -m venv --system-site-packages --without-pip pilot-env
task_python=pilot-env/bin/python
# Preserve the image's tested CUDA pair; fail instead of downloading a new one.
"$task_python" -c 'import torch, torchvision; print("torch=="+torch.__version__); print("torchvision=="+torchvision.__version__)' > runtime-constraints.txt
timeout --signal=TERM --kill-after=15s 12m "$task_python" -m pip install -c runtime-constraints.txt -r distillation/requirements.txt
"$task_python" -m pip freeze > output/packages.txt
nvidia-smi > output/nvidia-smi.txt
common=(--config distillation/configs/gce-pilot.json --output output/source --train-pairs 64 --eval-pairs 8 --precision bf16)
timeout --signal=TERM --kill-after=15s 30m "$task_python" -m distillation.experiment "${common[@]}" --prepare-only
timeout --signal=TERM --kill-after=15s 45m "$task_python" -m distillation.experiment "${common[@]}" --resume --stop-after geometry
"$task_python" -m distillation.diagnostic_suite --source output/source --output output/diagnostics \
  --profile pilot --updates 20 --max-seconds 4500 --execute
