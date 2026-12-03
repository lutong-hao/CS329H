#!/usr/bin/env bash
# Prepare a smaller immutable source from cached data after the old writer stops.
#SBATCH --job-name=public2k64-subset
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x-%j.out
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the repository directory}"
export PICK_PUBLIC_TRAIN_PROMPTS="${PICK_PUBLIC_TRAIN_PROMPTS:-2000}"
case "$PICK_PUBLIC_TRAIN_PROMPTS" in
  1000|2000) ;;
  *) printf 'Reduction requires PICK_PUBLIC_TRAIN_PROMPTS=1000 or 2000.\n' >&2; exit 2 ;;
esac
export PICK_PUBLIC5K_MIN_TEACHER_IMAGES=14 PICK_PUBLIC5K_TEACHER_POLICY=student_resolution
source cluster/public5k64_env.sh
[[ $# == 2 ]] || { printf 'Usage: subset_public2k.sbatch SOURCE_INPUTS NEW_INPUTS\n' >&2; exit 2; }
pick_jobs=$(squeue --noheader --user="$(id -un)" --format='%j')
if [[ "$pick_jobs" == *public5k64-geometry* ]]; then
  printf 'The old geometry writer is active; no subset has been created.\n' >&2; exit 1;
fi
if [[ "$PICK_PUBLIC_EVAL_PROMPTS" != 500 ]]; then
  pick_active=$(squeue --noheader --user="$(id -un)" --states=RUNNING,COMPLETING,CONFIGURING --format='%j')
  [[ "$pick_active" != *public1k64-geometry* ]] || {
    printf 'The current public1k64 geometry writer is active; no development subset has been created.\n' >&2; exit 1;
  }
fi
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-2}"
exec "$PICK_VENV/bin/python" -u -m distillation.subset_public_banks \
  --source "$1" --output "$2" \
  --config "$PICK_PUBLIC5K_CONFIG" \
  --train-prompts "$PICK_PUBLIC_TRAIN_PROMPTS" --eval-prompts "$PICK_PUBLIC_EVAL_PROMPTS" --source-stopped
