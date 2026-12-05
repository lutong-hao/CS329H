#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
cd "$PICK_REPO_ROOT"
export PYTHONUNBUFFERED=1

pick_log() {
  printf '[%s] %s\n' "$(date -u '+%Y-%m-%dT%H:%M:%SZ')" "$*"
}

pick_log "Starting environment setup on $(hostname)"

if [[ "$(uname -s)" != Linux ]]; then
  printf 'This environment setup targets the Linux Stanford cluster.\n' >&2
  exit 1
fi
if [[ -z "${SLURM_JOB_ID:-}" ]]; then
  printf 'Run this setup in a CPU allocation: sbatch cluster/setup.sbatch\n' >&2
  exit 1
fi

pick_python_ok() {
  [[ -n "$1" && -x "$1" ]] && "$1" -c 'import sys; sys.exit(sys.version_info < (3, 10))'
}

pick_python="${PICK_PYTHON:-}"
if [[ -n "$pick_python" ]]; then
  pick_python="$(command -v "$pick_python")" || {
    printf 'PICK_PYTHON does not identify an available interpreter.\n' >&2
    exit 1
  }
  if ! pick_python_ok "$pick_python"; then
    printf 'PICK_PYTHON must select Python 3.10 or newer.\n' >&2
    exit 1
  fi
else
  pick_existing_path=/soalnas/share/data/lhao/cs329h/tools/python-path.txt
  if [[ -r "$pick_existing_path" ]]; then
    IFS= read -r pick_python < "$pick_existing_path" || true
  fi
  if ! pick_python_ok "$pick_python"; then
    pick_python=""
    for pick_candidate in python3.11 python3; do
      pick_candidate_path="$(command -v "$pick_candidate" || true)"
      if pick_python_ok "$pick_candidate_path"; then
        pick_python="$pick_candidate_path"
        break
      fi
    done
  fi
  if [[ -z "$pick_python" ]]; then
    printf 'Set PICK_PYTHON to an available Python 3.10+ interpreter.\n' >&2
    exit 1
  fi
fi

mkdir -p "$PICK_PROJECT_ROOT" "$PICK_OUTPUT_ROOT" "$HF_HOME" "$PIP_CACHE_DIR"
if [[ ! -x "$PICK_VENV/bin/python" ]]; then
  pick_log "Creating environment at $PICK_VENV using $pick_python"
  "$pick_python" -m venv "$PICK_VENV"
else
  pick_log "Reusing environment at $PICK_VENV"
fi
pick_python="$PICK_VENV/bin/python"
if ! pick_python_ok "$pick_python"; then
  printf 'Existing PICK_VENV must contain Python 3.10 or newer.\n' >&2
  exit 1
fi
pick_log 'Updating pip'
"$pick_python" -m pip install --upgrade pip
pick_log 'Installing PyTorch, torchvision and CUDA libraries'
"$pick_python" -m pip install torch==2.8.0 torchvision==0.23.0 \
  --index-url https://download.pytorch.org/whl/cu126
pick_log 'Installing remaining experiment dependencies'
"$pick_python" -m pip install -r requirements.txt
pick_log 'Checking dependency compatibility'
"$pick_python" -m pip check
pick_log 'Checking framework imports and CPU tensor operations'
"$pick_python" - <<'PY'
import torch
import torchvision
import distillation.models
import distillation.transport

assert torch.__version__.split('+')[0] == '2.8.0', torch.__version__
assert torchvision.__version__.split('+')[0] == '0.23.0', torchvision.__version__
assert torch.version.cuda == '12.6', torch.version.cuda
assert torch.ones(2).sum().item() == 2
print('Framework imports OK:', torch.__version__, torchvision.__version__, flush=True)
PY
pick_log 'Running CPU tests'
"$pick_python" -m unittest discover -s tests -v
pick_log 'Saving installed package versions'
"$pick_python" -m pip freeze > "$PICK_PROJECT_ROOT/environment.freeze.txt"
pick_log "Environment ready: $PICK_VENV"
