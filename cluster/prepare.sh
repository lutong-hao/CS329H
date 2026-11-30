#!/usr/bin/env bash
# CPU preparation: import/select cached image pairs and download model files.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
cd "$PICK_REPO_ROOT"
if [[ $# != 1 ]]; then
  printf 'Usage: bash cluster/prepare.sh smoke|pilot\n' >&2
  exit 2
fi
if [[ -z "${SLURM_JOB_ID:-}" ]]; then
  printf 'Run preparation in a CPU allocation: sbatch cluster/prepare.sbatch smoke|pilot\n' >&2
  exit 1
fi
pick_profile "$1"
if [[ ! -x "$PICK_VENV/bin/python" ]]; then
  printf 'Environment missing. Complete cluster/setup.sbatch first.\n' >&2
  exit 1
fi
export HF_HUB_OFFLINE=0
export HF_DATASETS_OFFLINE=0
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"
if [[ "$PICK_SOURCE" == generated && ! -f "$PICK_GENERATED_DATA/manifest.jsonl" ]]; then
  if [[ -z "$PICK_TEACHER_TRAIN" || -z "$PICK_TEACHER_VALIDATION" ]]; then
    printf 'Set PICK_TEACHER_TRAIN and PICK_TEACHER_VALIDATION to the source image directories before importing generated pairs.\n' >&2
    exit 2
  fi
  "$PICK_VENV/bin/python" -u -m distillation.import_generated \
    --train "$PICK_TEACHER_TRAIN" --validation "$PICK_TEACHER_VALIDATION" \
    --output "$PICK_GENERATED_DATA"
fi
if [[ -f "$PICK_OUTPUT_DIR/request.json" ]]; then
  PICK_EXPERIMENT_ARGS+=(--resume)
fi
"$PICK_VENV/bin/python" -u -m distillation.experiment \
  "${PICK_EXPERIMENT_ARGS[@]}" --prepare-only
