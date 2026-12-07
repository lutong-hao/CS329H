#!/usr/bin/env bash
#SBATCH --job-name=public5k64-data
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=2-00:00:00
#SBATCH --output=logs/%x-%j.out
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the repository}"
source cluster/public5k64_env.sh
export HF_HUB_OFFLINE=0 HF_DATASETS_OFFLINE=0 PYTHONUNBUFFERED=1
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
if [[ "$PICK_PUBLIC5K_MIN_TEACHER_IMAGES" == 14 ]]; then
  "$PICK_VENV/bin/python" -u -m distillation.public_banks finalize-cached \
    --output "$PICK_PUBLIC5K_BANK" --finalized-output "$PICK_PUBLIC5K_MATERIALIZED" \
    --min-teacher-images 14
else
  "$PICK_VENV/bin/python" -u -m distillation.public_banks materialize \
    --output "$PICK_PUBLIC5K_BANK" --max-transfer-gib "${PICK_PUBLIC5K_TRANSFER_GIB:-400}"
fi
pick_resume=()
[[ ! -f "$PICK_PUBLIC5K_INPUTS/request.json" ]] || pick_resume=(--resume)
"$PICK_VENV/bin/python" -u -m distillation.experiment \
  --config "$PICK_PUBLIC5K_CONFIG" --output "$PICK_PUBLIC5K_INPUTS" \
  --manifest "$PICK_PUBLIC5K_MATERIALIZED/data/comparisons.jsonl" --images "$PICK_PUBLIC5K_BANK/data" \
  --allow-unlabeled --train-pairs 5000 --eval-pairs 500 --eval-samples 4 \
  --updates 625 --max-rows 1000000 --precision fp32 --prepare-only \
  ${pick_resume[@]+"${pick_resume[@]}"}
