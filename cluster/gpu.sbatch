#!/usr/bin/env bash
# Usage: sbatch cluster/gpu.sbatch smoke|geometry|train|geometry10k|geometry10k-inputs|benchmark10k|train10k
#SBATCH --job-name=pickscore-gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --gres=gpu:1
#SBATCH --time=12:00:00
#SBATCH --output=logs/%x-%j.out
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the cloned repository}"
source cluster/env.sh
cd "$PICK_REPO_ROOT"
if [[ $# != 1 ]]; then
  printf 'Usage: sbatch cluster/gpu.sbatch smoke|geometry|train|geometry10k|geometry10k-inputs|benchmark10k|train10k\n' >&2
  exit 2
fi
case "$1" in
  smoke) pick_profile smoke ;;
  geometry) pick_profile pilot; PICK_EXPERIMENT_ARGS+=(--stop-after geometry) ;;
  train) pick_profile pilot ;;
  geometry10k) pick_profile public10k; PICK_EXPERIMENT_ARGS+=(--stop-after geometry) ;;
  geometry10k-inputs) pick_profile public10k-inputs; PICK_EXPERIMENT_ARGS+=(--stop-after geometry) ;;
  benchmark10k) pick_profile public10k; PICK_EXPERIMENT_ARGS+=(--stop-after-updates "${PICK_BENCHMARK_UPDATES:-20}") ;;
  train10k) pick_profile public10k ;;
  *) printf 'Expected mode smoke, geometry, train, geometry10k, geometry10k-inputs, benchmark10k or train10k.\n' >&2; exit 2 ;;
esac
if [[ ! -x "$PICK_VENV/bin/python" ]]; then
  printf 'Environment missing. Complete cluster/setup.sbatch first.\n' >&2
  exit 1
fi
if [[ ! -f "$PICK_OUTPUT_DIR/request.json" || ! -f "$PICK_OUTPUT_DIR/resolved-config.json" || ! -f "$PICK_OUTPUT_DIR/prepared-models.json" ]]; then
  printf 'Prepared run missing at %s. Complete CPU preparation first.\n' "$PICK_OUTPUT_DIR" >&2
  exit 1
fi
if [[ ( "$1" == train || "$1" == train10k || "$1" == benchmark10k ) && ! -f "$PICK_OUTPUT_DIR/geometry.complete" ]]; then
  pick_geometry_mode=geometry
  [[ "$1" != train10k && "$1" != benchmark10k ]] || pick_geometry_mode=geometry10k
  printf 'Fit the geometry first: sbatch cluster/gpu.sbatch %s\n' "$pick_geometry_mode" >&2
  exit 1
fi
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export HF_HUB_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export PYTHONUNBUFFERED=1
"$PICK_VENV/bin/python" -u -m distillation.experiment \
  "${PICK_EXPERIMENT_ARGS[@]}" --resume
