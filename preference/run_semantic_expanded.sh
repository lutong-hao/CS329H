#!/usr/bin/env bash
# Existing CPU VM; inputs remain read-only and outputs live in a new user folder.
set -euo pipefail
code="$(cd "$(dirname "$0")" && pwd)"
out="${1:?Supply a fresh output directory}"
mkdir "$out"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
python=/opt/siglip-attention/env/bin/python
finish() { status=$?; printf '%s\n' "$status" > "$out/exit-code"; date -u +%Y-%m-%dT%H:%M:%SZ > "$out/finished-utc"; }
trap finish EXIT
date -u +%Y-%m-%dT%H:%M:%SZ > "$out/started-utc"
"$python" -m unittest discover -s "$code/../tests" -p 'test_semantic*.py' -v
timeout --signal=TERM --kill-after=30s 6m "$python" -u "$code/semantic_trained.py" \
    --out "$out/smoke" --smoke
timeout --signal=TERM --kill-after=30s 46m "$python" -u "$code/semantic_trained.py" \
    --out "$out/full" --geometry-prompts 64 --control-prompts 4096
