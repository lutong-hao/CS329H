#!/usr/bin/env bash
# Create the variant first; submit from the repository with an absolute output.
# Usage: sbatch cluster/variant.sbatch /absolute/path/to/fresh-variant [ABSOLUTE_UPDATE_CAP]
# Submit the same command again after failure to resume that variant.
#SBATCH --job-name=pickscore-variant
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --gres=gpu:1
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x-%j.out
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the cloned repository}"
source cluster/env.sh
cd "$PICK_REPO_ROOT"
if [[ ( $# != 1 && $# != 2 ) || "$1" != /* ]]; then
  printf 'Usage: sbatch cluster/variant.sbatch /absolute/path/to/fresh-variant [ABSOLUTE_UPDATE_CAP]\n' >&2
  exit 2
fi
if [[ ! -x "$PICK_VENV/bin/python" ]]; then
  printf 'Environment missing. Complete cluster/setup.sbatch first.\n' >&2
  exit 1
fi
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export HF_HUB_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export PYTHONUNBUFFERED=1
pick_execution_args=(run "$1")
if [[ $# == 2 ]]; then
  [[ "$2" =~ ^[1-9][0-9]*$ ]] || { printf 'Update cap must be a positive integer.\n' >&2; exit 2; }
  pick_execution_args+=(--stop-after-updates "$2")
fi
pick_timing_phase=train
pick_timing_scope=training_and_final_evaluation
if [[ $# == 2 ]]; then
  pick_timing_phase=benchmark
  pick_timing_scope=training
fi
pick_timing_id="${SLURM_JOB_ID:-manual-$(date -u +%Y%m%dT%H%M%S)-$$}"
[[ "$pick_timing_id" =~ ^[a-zA-Z0-9_-]+$ ]] || { printf 'Invalid timing invocation ID.\n' >&2; exit 2; }
pick_timing_receipt="$PICK_OUTPUT_ROOT/experiment-timings/$(basename "$1")/training-$pick_timing_id.json"
exec "$PICK_VENV/bin/python" -u cluster/time_command.py \
  --receipt "$pick_timing_receipt" --run "$1" --phase "$pick_timing_phase" \
  --method ot --scope "$pick_timing_scope" --python "$PICK_VENV/bin/python" \
  -- "$PICK_VENV/bin/python" -u cluster/fork_training.py "${pick_execution_args[@]}"
