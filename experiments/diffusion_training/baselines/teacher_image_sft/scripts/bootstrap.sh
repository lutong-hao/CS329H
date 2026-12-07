#!/usr/bin/env bash
# Run on the Linux cluster/VM; downloads dependencies, not model checkpoints.
set -euo pipefail
cd "$(dirname "$0")/.."
spot_python="${SPOT_PYTHON:-python3.11}"
spot_venv="${SPOT_VENV:-.venv}"
spot_cuda="${SPOT_CUDA_WHEELS:-cu126}"
if [[ "$spot_cuda" != cu126 && "$spot_cuda" != cu128 ]]; then
  echo 'SPOT_CUDA_WHEELS must be cu126 or cu128 for this torch version.' >&2
  exit 2
fi
"$spot_python" -c 'import sys,platform; assert sys.version_info[:2] == (3,11), "Use Python 3.11"; assert platform.system() == "Linux", "Run GPU setup on the Linux cluster or VM"'
"$spot_python" -m venv "$spot_venv"
"$spot_venv/bin/python" -m pip install --upgrade pip
"$spot_venv/bin/python" -m pip install torch==2.8.0 torchvision==0.23.0 --index-url "https://download.pytorch.org/whl/$spot_cuda"
"$spot_venv/bin/python" -m pip install -r requirements.txt
"$spot_venv/bin/python" -m pip check
"$spot_venv/bin/python" -m pip freeze > environment.freeze.txt
echo "Environment prepared at $spot_venv. Run scripts/preflight.py inside a GPU allocation next."
