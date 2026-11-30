#!/usr/bin/env bash
# Usage: sbatch cluster/controlled.sbatch SOURCE_RUN NEW_OUTPUT_ROOT
# The three controls run sequentially by default to limit GPU occupancy.
#SBATCH --job-name=pickscore-controlled
#SBATCH --array=0-2%1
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
  *) printf 'Expected array task 0, 1, or 2.\n' >&2; exit 2 ;;
esac
"$PICK_VENV/bin/python" -u -m distillation.controlled_diagnostic \
  --source "$1" --output "$2/$label" --mode "$mode" \
  --preservation-weight "$weight" --prompts 4 \
  --updates "${PICK_DIAGNOSTIC_UPDATES:-100}" --learning-rate 1e-5 \
  --evaluate-every 10 --gradient-every 25
