#!/usr/bin/env bash
# Usage: sbatch cluster/controlled.sbatch SOURCE_RUN NEW_OUTPUT_ROOT
# Four controls run sequentially by default to limit GPU occupancy.
#SBATCH --job-name=pickscore-controlled
#SBATCH --array=0-3%1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --gres=gpu:1
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x-%A_%a.out
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the cloned repository}"
source cluster/env.sh
cd "$PICK_REPO_ROOT"
if [[ $# != 2 ]]; then
  printf 'Usage: sbatch cluster/controlled.sbatch SOURCE_RUN NEW_OUTPUT_ROOT\n' >&2
  exit 2
fi
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONUNBUFFERED=1
case "${SLURM_ARRAY_TASK_ID:?Submit this script as a Slurm array}" in
  0) mode=selective; weight=0.01; label=selective-pres1e-2 ;;
  1) mode=selective; weight=0; label=selective-pres0 ;;
  2) mode=reward; weight=0; label=reward-pres0 ;;
  3) mode=selective; weight=0.001; label=selective-pres1e-3 ;;
  *) printf 'Expected array task 0, 1, 2, or 3.\n' >&2; exit 2 ;;
esac
pick_diagnostic_options=(--student-samples "${PICK_DIAGNOSTIC_STUDENT_SAMPLES:-2}")
if [[ -n "${PICK_DIAGNOSTIC_TEACHER_SAMPLES:-}" ]]; then
  pick_diagnostic_options+=(--teacher-samples "$PICK_DIAGNOSTIC_TEACHER_SAMPLES")
fi
if [[ -n "${PICK_DIAGNOSTIC_PRECISION:-}" ]]; then
  pick_diagnostic_options+=(--precision "$PICK_DIAGNOSTIC_PRECISION")
fi
if [[ -n "${PICK_DIAGNOSTIC_GRADIENT_STEPS:-}" ]]; then
  if [[ ! "$PICK_DIAGNOSTIC_GRADIENT_STEPS" =~ ^[1-9][0-9]*$ ]]; then
    printf 'PICK_DIAGNOSTIC_GRADIENT_STEPS must be a positive integer.\n' >&2
    exit 2
  fi
  # The Python source-contract check also enforces <= source.student_steps.
  pick_diagnostic_options+=(--gradient-steps "$PICK_DIAGNOSTIC_GRADIENT_STEPS")
fi
if [[ -n "${PICK_DIAGNOSTIC_MAX_GRAD_NORM:-}" ]]; then
  pick_diagnostic_options+=(--max-grad-norm "$PICK_DIAGNOSTIC_MAX_GRAD_NORM")
fi
if [[ -n "${PICK_DIAGNOSTIC_INITIAL_STATE:-}" ]]; then
  if [[ ! -f "$PICK_DIAGNOSTIC_INITIAL_STATE" || ! -r "$PICK_DIAGNOSTIC_INITIAL_STATE" ]]; then
    printf 'PICK_DIAGNOSTIC_INITIAL_STATE must be a readable step-zero state file.\n' >&2
    exit 2
  fi
  # Python validates its step, source hashes, plan and exact adapter restore.
  pick_diagnostic_options+=(--initial-state "$PICK_DIAGNOSTIC_INITIAL_STATE")
fi
if [[ -n "${PICK_DIAGNOSTIC_UPDATE_SCALES:-}" ]]; then
  # Split values without evaluating shell text or expanding filenames. The
  # diagnostic validates positive finite scales and --check-frozen-update.
  read -r -a pick_update_scales <<< "$PICK_DIAGNOSTIC_UPDATE_SCALES"
  pick_diagnostic_options+=(--update-scales "${pick_update_scales[@]}")
fi
case "${PICK_DIAGNOSTIC_STRICT_NUMERICS:-0}" in
  1) pick_diagnostic_options+=(--strict-numerics) ;;
  0) ;;
  *) printf 'PICK_DIAGNOSTIC_STRICT_NUMERICS must be 0 or 1.\n' >&2; exit 2 ;;
esac
case "${PICK_DIAGNOSTIC_CHECK_FROZEN_UPDATE:-0}" in
  1) pick_diagnostic_options+=(--check-frozen-update) ;;
  0) ;;
  *) printf 'PICK_DIAGNOSTIC_CHECK_FROZEN_UPDATE must be 0 or 1.\n' >&2; exit 2 ;;
esac
"$PICK_VENV/bin/python" -u -m distillation.controlled_diagnostic \
  --source "$1" --output "$2/$label" --mode "$mode" \
  --preservation-weight "$weight" --prompts "${PICK_DIAGNOSTIC_PROMPTS:-4}" \
  --updates "${PICK_DIAGNOSTIC_UPDATES:-100}" --learning-rate "${PICK_DIAGNOSTIC_LEARNING_RATE:-1e-5}" \
  --evaluate-every "${PICK_DIAGNOSTIC_EVALUATE_EVERY:-10}" \
  --gradient-every "${PICK_DIAGNOSTIC_GRADIENT_EVERY:-25}" "${pick_diagnostic_options[@]}"
