#!/usr/bin/env bash
# Source from Bash. Keep this experiment separate from the parent SFT project.
export PICK_REPO_ROOT="${PICK_REPO_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
export PICK_PROJECT_ROOT="${PICK_PROJECT_ROOT:-$PICK_REPO_ROOT}"
export PICK_VENV="${PICK_VENV:-$PICK_PROJECT_ROOT/.venv}"
export PICK_OUTPUT_ROOT="${PICK_OUTPUT_ROOT:-$PICK_PROJECT_ROOT/output}"
export PICK_HF_HOME="${PICK_HF_HOME:-$PICK_PROJECT_ROOT/cache/huggingface}"
export PICK_PIP_CACHE="${PICK_PIP_CACHE:-$PICK_PROJECT_ROOT/cache/pip}"
export PICK_SOURCE="${PICK_SOURCE:-generated}"
export PICK_TEACHER_TRAIN="${PICK_TEACHER_TRAIN:-}"
export PICK_TEACHER_VALIDATION="${PICK_TEACHER_VALIDATION:-}"
export PICK_GENERATED_DATA="${PICK_GENERATED_DATA:-$PICK_PROJECT_ROOT/data/generated-pairs}"
export HF_HOME="$PICK_HF_HOME"
export PIP_CACHE_DIR="$PICK_PIP_CACHE"
export HF_HUB_DISABLE_TELEMETRY=1
export TOKENIZERS_PARALLELISM=false

# One argument list for both CPU preparation and GPU execution. Changing these
# settings after preparation requires a new run (for example PICK_RUN_NAME).
pick_profile() {
  local pick_profile_name="${1:-}"
  local pick_train_pairs pick_eval_pairs pick_updates
  local pick_eval_samples=2 pick_max_rows=100000
  local pick_precision=fp16
  local pick_config="$PICK_REPO_ROOT/distillation/configs/comparison64.json"
  local pick_run_name="$PICK_SOURCE-$pick_profile_name"
  case "$PICK_SOURCE" in
    generated|comparisons) ;;
    *) printf 'PICK_SOURCE must be generated or comparisons.\n' >&2; return 2 ;;
  esac
  case "$pick_profile_name" in
    smoke) pick_train_pairs=64; pick_eval_pairs=8; pick_updates=2 ;;
    pilot)
      pick_updates=100
      if [[ "$PICK_SOURCE" == generated ]]; then
        pick_train_pairs=500; pick_eval_pairs=50
      else
        pick_train_pairs=512; pick_eval_pairs=128
      fi
      ;;
    public10k|public10k-inputs)
      if [[ "$PICK_SOURCE" != comparisons ]]; then
        printf 'public10k requires PICK_SOURCE=comparisons (public SDXL-family pairs).\n' >&2
        return 2
      fi
      pick_train_pairs=10000; pick_eval_pairs=500; pick_updates=1250
      pick_eval_samples=4; pick_max_rows=1000000
      pick_config="$PICK_REPO_ROOT/distillation/configs/public10k-balanced2-fp32.json"
      pick_run_name=public10k-balanced2-pres5e-3-fp32
      pick_precision=fp32
      if [[ "$pick_profile_name" == public10k-inputs ]]; then
        pick_config="$PICK_REPO_ROOT/distillation/configs/public10k-inputs-fp32.json"
        pick_run_name=public10k-inputs-fp32
      fi
      ;;
    *) printf 'Expected profile smoke, pilot, public10k or public10k-inputs.\n' >&2; return 2 ;;
  esac
  PICK_OUTPUT_DIR="$PICK_OUTPUT_ROOT/${PICK_RUN_NAME:-$pick_run_name}"
  PICK_EXPERIMENT_ARGS=(
    --config "${PICK_CONFIG:-$pick_config}"
    --output "$PICK_OUTPUT_DIR"
    --train-pairs "$pick_train_pairs"
    --eval-pairs "$pick_eval_pairs"
    --eval-samples "$pick_eval_samples"
    --updates "$pick_updates"
    --max-rows "$pick_max_rows"
    --precision "$pick_precision"
  )
  if [[ "$PICK_SOURCE" == generated ]]; then
    PICK_EXPERIMENT_ARGS+=(--manifest "$PICK_GENERATED_DATA/manifest.jsonl" --images / --allow-unlabeled)
  fi
}
