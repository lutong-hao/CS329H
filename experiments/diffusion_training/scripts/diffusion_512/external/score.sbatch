#!/bin/bash
#SBATCH --gres=gpu:h200nvl:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=112G
#SBATCH --time=04:00:00
#SBATCH --job-name=hpsv3-u150
#SBATCH --no-requeue
set -euo pipefail
umask 077
cd "${SLURM_SUBMIT_DIR:?Submit from the repository root}"
: "${PICK_512_ROOT:?Set PICK_512_ROOT to the saved 512px campaign directory}"
export PICK_512_ROOT
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
run="$PICK_512_ROOT/followups/external-preference-u150"
export PYTHONPATH="$run/setup/site:$run/setup/HPSv3:$PWD${PYTHONPATH:+:$PYTHONPATH}"
exec "${PICK_VENV:-$PWD/.venv}/bin/python" -u scripts/diffusion_512/external/score_hpsv3.py --run-dir "$run" "$@"
