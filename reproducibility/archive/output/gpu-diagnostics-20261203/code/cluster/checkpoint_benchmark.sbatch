#!/usr/bin/env bash
# Full development evaluation of the selected benchmark checkpoint, separate from final trajectories.
# Usage: sbatch cluster/checkpoint_benchmark.sbatch SOURCE RUN OUTPUT METHOD
#SBATCH --job-name=checkpoint-benchmark
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --gres=gpu:1
#SBATCH --time=12:00:00
#SBATCH --output=logs/%x-%j.out
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the repository}"
source cluster/public5k64_env.sh
[[ $# == 4 ]] || { printf 'Expected SOURCE RUN OUTPUT ot|diffusion_dpo.\n' >&2; exit 2; }
case "$4" in ot|diffusion_dpo) ;; *) exit 2 ;; esac
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONUNBUFFERED=1
pick_timing_dir="$PICK_OUTPUT_ROOT/experiment-timings/$(basename "$2")"
exec "$PICK_VENV/bin/python" cluster/time_command.py \
  --receipt "$pick_timing_dir/checkpoint-evaluation-${SLURM_JOB_ID:?}.json" \
  --run "$2" --phase checkpoint-evaluation --method "$4" \
  --scope checkpoint_evaluation --python "$PICK_VENV/bin/python" -- \
  "$PICK_VENV/bin/python" -u -m distillation.evaluate_checkpoints \
  --source "$1" --run "$2" --output "$3" --steps "$PICK_BENCHMARK_UPDATES" --retry-incomplete
