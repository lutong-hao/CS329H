#!/usr/bin/env bash
# Copy/validate frozen inputs on a CPU node before the new GPU experiment.
# Usage: sbatch cluster/variant_prepare.sbatch [SOURCE_RUN NEW_RUN [PRESERVATION_WEIGHT [UPDATES]]]
#SBATCH --job-name=pickscore-variant-prepare
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x-%j.out
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the cloned repository}"
source cluster/env.sh
cd "$PICK_REPO_ROOT"
if [[ $# != 0 && $# != 2 && $# != 3 && $# != 4 ]]; then
  printf 'Usage: sbatch cluster/variant_prepare.sbatch [SOURCE_RUN NEW_RUN [PRESERVATION_WEIGHT [UPDATES]]]\n' >&2
  exit 2
fi
if [[ ! -x "$PICK_VENV/bin/python" ]]; then
  printf 'Environment missing. Complete cluster/setup.sbatch first.\n' >&2
  exit 1
fi
export PYTHONUNBUFFERED=1
pick_variant_options=(
  --source "${1:-$PICK_OUTPUT_ROOT/generated-pilot}"
  --output "${2:-$PICK_OUTPUT_ROOT/generated-pilot-lr1e-5}"
  --learning-rate "${PICK_TRAIN_LEARNING_RATE:-1e-5}" --updates "${4-100}"
)
if [[ $# -ge 3 ]]; then
  pick_variant_options+=(--preservation-weight "$3")
fi
if [[ -n "${PICK_TRAIN_GRADIENT_STEPS:-}" ]]; then
  pick_variant_options+=(--gradient-steps "$PICK_TRAIN_GRADIENT_STEPS")
fi
if [[ -n "${PICK_TRAIN_STUDENT_BATCH:-}" ]]; then
  pick_variant_options+=(--student-batch "$PICK_TRAIN_STUDENT_BATCH")
fi
if [[ -n "${PICK_TRAIN_ACCUMULATION_STEPS:-}" ]]; then
  pick_variant_options+=(--accumulation-steps "$PICK_TRAIN_ACCUMULATION_STEPS")
fi
if [[ "${PICK_TRAIN_LINK_INPUTS:-0}" == 1 ]]; then
  pick_variant_options+=(--link-inputs)
fi
"$PICK_VENV/bin/python" -u cluster/fork_training.py create "${pick_variant_options[@]}"
