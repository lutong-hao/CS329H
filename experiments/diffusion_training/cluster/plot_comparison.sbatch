#!/usr/bin/env bash
# CPU-only verification and scientific plotting; no model inference.
#SBATCH --job-name=comparison-plots
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x-%j.out
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the repository}"
source cluster/env.sh
[[ $# == 4 ]] || { printf 'Expected PRES001_EVAL PRES0005_EVAL DPO_EVAL OUTPUT.\n' >&2; exit 2; }
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-2}" MPLBACKEND=Agg
exec "$PICK_VENV/bin/python" -u -m distillation.plot_trajectories \
  --pres001 "$1" --pres0005 "$2" --dpo "$3" --output "$4"
