#!/usr/bin/env bash
set -euo pipefail
TASK_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
export PYTHONPATH="$TASK_ROOT/.deps:$TASK_ROOT${PYTHONPATH:+:$PYTHONPATH}"
export MPLCONFIGDIR="$TASK_ROOT/.mplconfig"
export OMP_NUM_THREADS=2
export OPENBLAS_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=2
if [[ -n "${SYNTHETIC_PYTHON:-}" ]]; then
  exec "$SYNTHETIC_PYTHON" "$@"
elif [[ -x "$TASK_ROOT/.venv/bin/python" ]]; then
  exec "$TASK_ROOT/.venv/bin/python" "$@"
elif [[ -x /Users/gabrielvisotsky/springResearchTransformer/bin/python ]]; then
  # Read-only reuse of an existing Intel PyTorch environment on this Mac.
  exec arch -x86_64 /Users/gabrielvisotsky/springResearchTransformer/bin/python "$@"
else
  exec python3 "$@"
fi
