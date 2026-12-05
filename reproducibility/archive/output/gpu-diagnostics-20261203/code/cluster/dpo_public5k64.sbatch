#!/usr/bin/env bash
# Usage: sbatch cluster/dpo_public5k64.sbatch SOURCE OUTPUT benchmark|train|evaluate BETA LR EVALUATIONS
#SBATCH --job-name=public5k64-dpo
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --gres=gpu:1
#SBATCH --time=3-00:00:00
#SBATCH --output=logs/%x-%j.out
set -euo pipefail
pick_timing_child=0
if [[ "${1:-}" == --timing-child ]]; then
  pick_timing_child=1
  shift
fi
cd "${SLURM_SUBMIT_DIR:?Submit from the repository}"
source cluster/public5k64_env.sh
[[ $# == 6 ]] || { printf 'Expected SOURCE OUTPUT benchmark|train|evaluate BETA LR EVALUATIONS.\n' >&2; exit 2; }
case "$3" in benchmark|train|evaluate) ;; *) exit 2 ;; esac
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONUNBUFFERED=1
if [[ "$3" != evaluate && "$pick_timing_child" == 0 ]]; then
  pick_timing_phase=train
  [[ "$3" != benchmark ]] || pick_timing_phase=benchmark
  pick_timing_id="${SLURM_JOB_ID:-manual-$(date -u +%Y%m%dT%H%M%S)-$$}"
  [[ "$pick_timing_id" =~ ^[a-zA-Z0-9_-]+$ ]] || { printf 'Invalid timing invocation ID.\n' >&2; exit 2; }
  pick_timing_receipt="$PICK_OUTPUT_ROOT/experiment-timings/$(basename "$2")/training-$pick_timing_id.json"
  exec "$PICK_VENV/bin/python" -u cluster/time_command.py \
    --receipt "$pick_timing_receipt" --run "$2" --phase "$pick_timing_phase" \
    --method diffusion_dpo --scope preparation_and_training --python "$PICK_VENV/bin/python" \
    -- bash "$PICK_REPO_ROOT/cluster/dpo_public5k64.sbatch" --timing-child "$@"
fi
if [[ "$3" == evaluate ]]; then
  "$PICK_VENV/bin/python" -u -m distillation.evaluate_checkpoints \
    --source "$1" --run "$2" --output "$6" --every 200 --retry-incomplete
  exit 0
fi
"$PICK_VENV/bin/python" -u -m distillation.dpo prepare \
  --source "$1" --output "$2" --updates "$PICK_PUBLIC_UPDATES" --beta "$4" --learning-rate "$5" \
  --accumulation-steps "$PICK_PUBLIC_ACCUMULATION_STEPS" --checkpoint-every 200 --preference-source pickscore \
  --pairing-policy bank_cover --resume
"$PICK_VENV/bin/python" - "$2" <<'PY'
import json, os, sys
from pathlib import Path
r = json.loads((Path(sys.argv[1])/'dpo-config.json').read_text())
train_prompts = int(os.environ['PICK_PUBLIC_TRAIN_PROMPTS'])
eval_prompts = int(os.environ['PICK_PUBLIC_EVAL_PROMPTS'])
if (r.get('schema_version') != 3 or r.get('pairing_policy') != 'bank_cover'
        or (r.get('train_prompts'),r.get('heldout_prompts')) != (train_prompts,eval_prompts)
        or r.get('eligible_pairs',0) < train_prompts or r.get('tied_pairs',0) != 0
        or r.get('unique_training_images',0) < train_prompts*int(os.environ['PICK_PUBLIC5K_MIN_TEACHER_IMAGES'])
        or r.get('config',{}).get('min_teacher_samples') != int(os.environ['PICK_PUBLIC5K_MIN_TEACHER_IMAGES'])):
    raise SystemExit('Incomplete grouped DPO coverage; inspect pairing provenance before training.')
PY
pick_cap=()
[[ "$3" != benchmark ]] || pick_cap=(--stop-after-updates "$PICK_BENCHMARK_UPDATES")
"$PICK_VENV/bin/python" -u -m distillation.dpo train --output "$2" --resume ${pick_cap[@]+"${pick_cap[@]}"}
