#!/usr/bin/env bash
# All resources and dependencies are explicit in public1k512.py.
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --no-requeue
set -euo pipefail
[[ $# == 2 ]] || { printf 'Expected CAMPAIGN_JSON STAGE\n' >&2; exit 2; }
cd "${SLURM_SUBMIT_DIR:?Submit from the experiment repository}"
source cluster/env.sh
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
exec "$PICK_VENV/bin/python" -B -u cluster/public1k512.py worker --campaign "$1" --stage "$2"
