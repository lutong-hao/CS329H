#!/bin/bash
#SBATCH --gres=gpu:a6000:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=56G
#SBATCH --time=04:00:00
#SBATCH --array=0-5%3
#SBATCH --job-name=u150-external-images
#SBATCH --no-requeue
set -euo pipefail
umask 077
cd "${SLURM_SUBMIT_DIR:?Submit from the repository root}"
: "${PICK_512_ROOT:?Set PICK_512_ROOT to the saved 512px campaign directory}"
export PICK_512_ROOT
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
exec "${PICK_VENV:-$PWD/.venv}/bin/python" -u scripts/diffusion_512/external/render.py "$SLURM_ARRAY_TASK_ID"
