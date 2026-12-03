#!/usr/bin/env bash
#SBATCH --job-name=public5k64-gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --gres=gpu:1
#SBATCH --time=3-00:00:00
#SBATCH --output=logs/%x-%j.out
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the repository}"
source cluster/public5k64_env.sh
pick_inputs="$PICK_PUBLIC5K_INPUTS"
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 PYTHONUNBUFFERED=1
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
if [[ $# == 1 && "$1" == geometry ]]; then
  "$PICK_VENV/bin/python" -u -m distillation.experiment \
    --config "$PICK_PUBLIC5K_CONFIG" --output "$pick_inputs" \
    --manifest "$PICK_PUBLIC5K_MATERIALIZED/data/comparisons.jsonl" \
    --images "$PICK_PUBLIC_IMAGES" \
    --allow-unlabeled --train-pairs "$PICK_PUBLIC_TRAIN_PROMPTS" --eval-pairs "$PICK_PUBLIC_EVAL_PROMPTS" --eval-samples 4 \
    --updates "$PICK_PUBLIC_UPDATES" --max-rows 1000000 --precision fp32 --stop-after geometry --resume
elif [[ $# == 3 && "$1" == evaluate ]]; then
  "$PICK_VENV/bin/python" -u -m distillation.evaluate_checkpoints \
    --source "$pick_inputs" --run "$2" --output "$3" --every 200 --retry-incomplete
else
  printf 'Usage: public5k64_gpu.sbatch geometry | evaluate TRAIN_OUTPUT EVALUATION_OUTPUT\n' >&2
  exit 2
fi
