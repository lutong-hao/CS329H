#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
task_python="${CS329H_PYTHON:-python}"
"$task_python" - <<'PY'
import sys
import torch
assert sys.version_info >= (3, 10), 'Python 3.10+ is required'
version = tuple(int(v) for v in torch.__version__.split('+')[0].split('.')[:2])
assert (2, 7) <= version < (3, 0), 'Install CUDA PyTorch 2.7+ and its matching torchvision build first'
assert torch.cuda.is_available(), 'Select a CUDA GPU runtime before running'
import torchvision
print('GPU:', torch.cuda.get_device_name(0), '| PyTorch:', torch.__version__, '| torchvision:', torchvision.__version__)
PY
"$task_python" -m pip install -r requirements.txt
"$task_python" -u -m distillation.experiment "$@"
