#!/usr/bin/env bash
# CPU allocation for streaming, decoding, hashing and caching comparison data.
#SBATCH --job-name=pickscore-prepare
#SBATCH --account=soal
#SBATCH --partition=soal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x-%j.out
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the cloned repository}"
bash cluster/prepare.sh "$@"
