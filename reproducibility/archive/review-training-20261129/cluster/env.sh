#!/usr/bin/env bash
# Source from Bash. Keep this experiment separate from the parent SFT project.
export PICK_REPO_ROOT="${PICK_REPO_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
export PICK_PROJECT_ROOT="${PICK_PROJECT_ROOT:-/soalnas/share/data/lhao/cs329h-pickscore}"
export PICK_VENV="${PICK_VENV:-$PICK_PROJECT_ROOT/.venv}"
export PICK_OUTPUT_ROOT="${PICK_OUTPUT_ROOT:-$PICK_PROJECT_ROOT/output}"
export PICK_HF_HOME="${PICK_HF_HOME:-$PICK_PROJECT_ROOT/cache/huggingface}"
export PICK_PIP_CACHE="${PICK_PIP_CACHE:-$PICK_PROJECT_ROOT/cache/pip}"
export PICK_SOURCE="${PICK_SOURCE:-generated}"
export PICK_TEACHER_TRAIN="${PICK_TEACHER_TRAIN:-/soalnas/share/data/lhao/cs329h/runs/pilot/teacher_train}"
export PICK_TEACHER_VALIDATION="${PICK_TEACHER_VALIDATION:-/soalnas/share/data/lhao/cs329h/runs/pilot/teacher_validation}"
export PICK_GENERATED_DATA="${PICK_GENERATED_DATA:-$PICK_PROJECT_ROOT/data/generated-pairs}"
export HF_HOME="$PICK_HF_HOME"
export PIP_CACHE_DIR="$PICK_PIP_CACHE"
export HF_HUB_DISABLE_TELEMETRY=1
export TOKENIZERS_PARALLELISM=false

# One argument list for both CPU preparation and GPU execution. Changing these
# settings after preparation requires a new PICK_OUTPUT_ROOT.
pick_profile() {
  local pick_profile_name="${1:-}"
  local pick_train_pairs pick_eval_pairs pick_updates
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
    *) printf 'Expected profile smoke or pilot.\n' >&2; return 2 ;;
  esac
  PICK_OUTPUT_DIR="$PICK_OUTPUT_ROOT/$PICK_SOURCE-$pick_profile_name"
  PICK_EXPERIMENT_ARGS=(
    --config "$PICK_REPO_ROOT/distillation/configs/comparison64.json"
    --output "$PICK_OUTPUT_DIR"
    --train-pairs "$pick_train_pairs"
    --eval-pairs "$pick_eval_pairs"
    --eval-samples 2
    --updates "$pick_updates"
    --precision fp16
  )
  if [[ "$PICK_SOURCE" == generated ]]; then
    PICK_EXPERIMENT_ARGS+=(--manifest "$PICK_GENERATED_DATA/manifest.jsonl" --images / --allow-unlabeled)
  fi
}
