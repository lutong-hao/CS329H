#!/usr/bin/env bash
# Optional CPU-only reader of existing logs; never launches or modifies training.
#SBATCH --job-name=metrics-export
#SBATCH --output=logs/metrics-export-%j.out
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
#SBATCH --time=7-00:00:00
set -euo pipefail
cd "${PICK_REPO_ROOT:-${SLURM_SUBMIT_DIR:?Submit from the repository directory}}"
: "${WANDB_PROJECT_URL:?Set WANDB_PROJECT_URL to the destination project link}"
[[ $# -ge 1 ]] || { printf 'Pass one or more experiment output directories.\n' >&2; exit 2; }
[[ -x .wandb-venv/bin/python ]] || { printf 'Create the separate .wandb-venv environment first.\n' >&2; exit 1; }
exec .wandb-venv/bin/python cluster/wandb_metrics.py \
  --upload --follow --max-seconds "${PICK_METRICS_SECONDS:-604000}" --runs "$@"
