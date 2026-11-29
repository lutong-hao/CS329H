#!/usr/bin/env bash
# Submit from the cloned repository after creating logs/.
#SBATCH --job-name=pickscore-setup
#SBATCH --account=soal
#SBATCH --partition=soal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=06:00:00
#SBATCH --output=logs/%x-%j.out
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the cloned repository}"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
bash cluster/bootstrap.sh
