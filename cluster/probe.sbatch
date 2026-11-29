#!/usr/bin/env bash
# Usage: sbatch cluster/probe.sbatch [--output RUN --checkpoint CHECKPOINT --prompts 4]
#SBATCH --job-name=pickscore-probe
#SBATCH --account=soal
#SBATCH --partition=soal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --gres=gpu:a6000:1
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x-%j.out
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the cloned repository}"
source cluster/env.sh
cd "$PICK_REPO_ROOT"
if [[ ! -x "$PICK_VENV/bin/python" ]]; then
  printf 'Environment missing. Complete cluster/setup.sbatch first.\n' >&2
  exit 1
fi
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export HF_HUB_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export PYTHONUNBUFFERED=1
if [[ $# == 0 ]]; then
  set -- --output "$PICK_OUTPUT_ROOT/generated-pilot"
fi
"$PICK_VENV/bin/python" -u -m distillation.probe --strict-replay "$@"
