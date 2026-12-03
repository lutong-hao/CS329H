#!/usr/bin/env bash
# CPU preparation: import/select cached image pairs and download model files.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
cd "$PICK_REPO_ROOT"
if [[ $# != 1 ]]; then
  printf 'Usage: bash cluster/prepare.sh smoke|pilot|public10k|public10k-inputs\n' >&2
  exit 2
fi
if [[ -z "${SLURM_JOB_ID:-}" ]]; then
  printf 'Run preparation in a CPU allocation: sbatch cluster/prepare.sbatch smoke|pilot|public10k|public10k-inputs\n' >&2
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
if [[ ( "$1" == public10k || "$1" == public10k-inputs ) && ! -f "$PICK_OUTPUT_DIR/data/comparisons.jsonl" ]]; then
  pick_seed=$("$PICK_VENV/bin/python" -c 'import json,sys; print(json.load(open(sys.argv[1])).get("seed",329))' "${PICK_EXPERIMENT_ARGS[1]}")
  "$PICK_VENV/bin/python" -u -m distillation.public_preflight \
    --train-pairs 10000 --eval-pairs 500 --seed "$pick_seed" --max-rows 1000000 \
    --output "$PICK_OUTPUT_DIR/public-preflight.json"
fi
if [[ "$PICK_SOURCE" == generated && ! -f "$PICK_GENERATED_DATA/manifest.jsonl" ]]; then
  if [[ -z "$PICK_TEACHER_TRAIN" || -z "$PICK_TEACHER_VALIDATION" ]]; then
    printf 'Set PICK_TEACHER_TRAIN and PICK_TEACHER_VALIDATION to the source image directories before importing generated pairs.\n' >&2
    exit 2
  fi
  "$PICK_VENV/bin/python" -u -m distillation.import_generated \
    --train "$PICK_TEACHER_TRAIN" --validation "$PICK_TEACHER_VALIDATION" \
    --output "$PICK_GENERATED_DATA" --samples-per-prompt "${PICK_IMPORT_SAMPLES:-2}"
fi
if [[ -f "$PICK_OUTPUT_DIR/request.json" ]]; then
  PICK_EXPERIMENT_ARGS+=(--resume)
fi
"$PICK_VENV/bin/python" -u -m distillation.experiment \
  "${PICK_EXPERIMENT_ARGS[@]}" --prepare-only
if [[ "$1" == public10k-inputs ]]; then
  "$PICK_VENV/bin/python" -u -m distillation.public_data_audit --run "$PICK_OUTPUT_DIR"
fi
