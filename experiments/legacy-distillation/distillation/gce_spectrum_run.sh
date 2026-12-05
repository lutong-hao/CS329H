#!/usr/bin/env bash
# Only on the isolated, one-hour, auto-deleting GPU VM.
set -euo pipefail
cd /opt/cs329h-distillation-check
export HF_HOME=/opt/cs329h-distillation-check/hf-cache
export HF_HUB_DISABLE_TELEMETRY=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1
task_python=''
for candidate in /opt/pytorch/bin/python /opt/conda/bin/python /usr/local/bin/python3 /usr/bin/python3; do
  if [[ -x "$candidate" ]] && "$candidate" -c 'import sys, torch; assert sys.version_info >= (3, 10); assert torch.cuda.is_available()' 2>/dev/null; then
    task_python="$candidate"
    break
  fi
done
[[ -n "$task_python" ]] || { echo 'No preinstalled CUDA PyTorch runtime'; exit 2; }
"$task_python" -m venv --system-site-packages --without-pip spectrum-env
PYTHON=spectrum-env/bin/python
"$PYTHON" -m pip install -r distillation/requirements.txt
"$PYTHON" -m distillation.spectrum run --config distillation/configs/gce_spectrum.json --minutes 45
# Preserve diagnostics without downloading model weights or large image caches.
"$PYTHON" - <<'PY'
from pathlib import Path
import tarfile
root = Path('output/distillation/gce_spectrum')
with tarfile.open('spectrum-results.tgz', 'w:gz') as archive:
    for p in sorted(root.iterdir()):
        if p.is_file():
            archive.add(p)
    for p in sorted((root/'chunks').glob('*/compact.pt')):
        archive.add(p)
PY
echo SPECTRUM_COMPLETE
