#!/usr/bin/env bash
# Usage: sbatch cluster/gpu.sbatch smoke|geometry|train
#SBATCH --job-name=pickscore-gpu
#SBATCH --account=soal
#SBATCH --partition=soal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --gres=gpu:a6000:1
#SBATCH --time=12:00:00
#SBATCH --output=logs/%x-%j.out
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the cloned repository}"
source cluster/env.sh
cd "$PICK_REPO_ROOT"
if [[ $# != 1 ]]; then
  printf 'Usage: sbatch cluster/gpu.sbatch smoke|geometry|train\n' >&2
  exit 2
fi
case "$1" in
  smoke) pick_profile smoke ;;
  geometry) pick_profile pilot; PICK_EXPERIMENT_ARGS+=(--stop-after geometry) ;;
  train) pick_profile pilot ;;
  *) printf 'Expected mode smoke, geometry or train.\n' >&2; exit 2 ;;
esac
if [[ ! -x "$PICK_VENV/bin/python" ]]; then
  printf 'Environment missing. Complete cluster/setup.sbatch first.\n' >&2
  exit 1
fi
if [[ ! -f "$PICK_OUTPUT_DIR/request.json" || ! -f "$PICK_OUTPUT_DIR/resolved-config.json" || ! -f "$PICK_OUTPUT_DIR/prepared-models.json" ]]; then
  printf 'Prepared run missing at %s. Complete CPU preparation first.\n' "$PICK_OUTPUT_DIR" >&2
  exit 1
fi
if [[ "$1" == train && ! -f "$PICK_OUTPUT_DIR/geometry.complete" ]]; then
  printf 'Fit and inspect the pilot geometry first: sbatch cluster/gpu.sbatch geometry\n' >&2
  exit 1
fi
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export HF_HUB_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export PYTHONUNBUFFERED=1
"$PICK_VENV/bin/python" -u -m distillation.experiment \
  "${PICK_EXPERIMENT_ARGS[@]}" --resume
