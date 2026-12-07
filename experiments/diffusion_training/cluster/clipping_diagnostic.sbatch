#!/usr/bin/env bash
# Independent counterfactuals only; no production job is stopped or resumed.
#SBATCH --job-name=clipping-diagnostic
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --gres=gpu:1
#SBATCH --time=01:00:00
#SBATCH --output=logs/clipping-diagnostic-%j.out
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the isolated diagnostic code directory}"
source cluster/env.sh
[[ $# -ge 3 ]] || { printf 'Expected SOURCE CHECKPOINT FRESH_OUTPUT [diagnostic options].\n' >&2; exit 2; }
pick_diagnostic_source="$1"
pick_diagnostic_checkpoint="$2"
pick_diagnostic_output="$3"
shift 3
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
exec "$PICK_VENV/bin/python" -B -u -m distillation.clipping_diagnostic \
  --source "$pick_diagnostic_source" --checkpoint "$pick_diagnostic_checkpoint" \
  --output "$pick_diagnostic_output" "$@"
