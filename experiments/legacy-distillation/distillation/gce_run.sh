#!/usr/bin/env bash
# Run only on the new disposable GPU VM, never on the existing reward VM.
set -euo pipefail
cd /opt/cs329h-distillation-check
export HF_HOME=/opt/cs329h-distillation-check/hf-cache
export HF_HUB_DISABLE_TELEMETRY=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 PYTHONUNBUFFERED=1
export PIP_NO_CACHE_DIR=1

# Require a preinstalled CUDA PyTorch runtime rather than spending the budget
# downloading/replacing PyTorch. The launcher uses Google's PyTorch DLVM image.
task_python=''
for candidate in /opt/pytorch/bin/python /opt/conda/bin/python /usr/local/bin/python3 /usr/bin/python3; do
  if [[ -x "$candidate" ]] && "$candidate" -c 'import sys, torch; assert sys.version_info >= (3, 10); assert torch.cuda.is_available()' 2>/dev/null; then
    task_python="$candidate"
    break
  fi
done
if [[ -z "$task_python" ]]; then
  echo 'CHECK_FAILED: image lacks Python >=3.10 and CUDA PyTorch; no large runtime installation attempted'
  exit 2
fi
# DLVM includes pip but may omit Ubuntu's ensurepip/venv package. Inherit its
# pip along with torch; pip still installs into this venv's sys.prefix.
"$task_python" -m venv --system-site-packages --without-pip check-env
PYTHON=check-env/bin/python
"$PYTHON" -m pip install -r distillation/requirements.txt
"$PYTHON" - <<'PY'
import torch
print('GPU', torch.cuda.get_device_name(0), 'torch', torch.__version__, flush=True)
assert torch.cuda.is_bf16_supported()
PY
"$PYTHON" -m distillation.run all --config distillation/configs/gce_smoke.json
"$PYTHON" -m distillation.sample \
  --checkpoint output/distillation/gce_smoke/checkpoint-000002 \
  --prompt 'A watercolor painting of two foxes under a cherry tree.' \
  --output output/distillation/gce_smoke/preview
"$PYTHON" -m distillation.gce_verify
# Small result archive excludes downloaded weights and generated anchor tensors.
tar -czf results.tgz \
  output/distillation/gce_smoke/verification.json \
  output/distillation/gce_smoke/geometry-report.json \
  output/distillation/gce_smoke/train.jsonl \
  output/distillation/gce_smoke/protocol.json \
  output/distillation/gce_smoke/preview \
  output/distillation/gce_smoke/checkpoint-000002/pytorch_lora_weights.safetensors \
  output/distillation/gce_smoke/checkpoint-000002/config.json
echo 'DISTILLATION_CHECK_COMPLETE: copy results.tgz before the one-hour automatic deletion'
