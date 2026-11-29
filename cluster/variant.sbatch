#!/usr/bin/env bash
# Create the variant first; submit from the repository with an absolute output.
# Usage: sbatch cluster/variant.sbatch /absolute/path/to/fresh-variant
# Submit the same command again after failure to resume that variant.
#SBATCH --job-name=pickscore-variant
#SBATCH --account=soal
#SBATCH --partition=soal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --gres=gpu:a6000:1
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x-%j.out
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the cloned repository}"
source cluster/env.sh
cd "$PICK_REPO_ROOT"
if [[ $# != 1 || "$1" != /* ]]; then
  printf 'Usage: sbatch cluster/variant.sbatch /absolute/path/to/fresh-variant\n' >&2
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
"$PICK_VENV/bin/python" -u cluster/fork_training.py run "$1"
