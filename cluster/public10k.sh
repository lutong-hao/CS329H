#!/usr/bin/env bash
# Submit from an authenticated cluster terminal. No SSH or local downloads.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
cd "$PICK_REPO_ROOT"
if [[ $# -lt 1 || $# -gt 2 ]]; then
  printf 'Usage: bash cluster/public10k.sh prepare|controls|benchmark|train|inspect [matching|pres1e-3]\n' >&2
  exit 2
fi
pick_action="$1"
pick_method="${2:-matching}"
case "$pick_method" in
  matching) pick_weight=0 ;;
  pres1e-3) pick_weight=0.001 ;;
  *) printf 'Expected method matching or pres1e-3.\n' >&2; exit 2 ;;
esac
case "$pick_action" in prepare|controls|benchmark|train|inspect) ;;
  *) printf 'Expected prepare, controls, benchmark, train or inspect.\n' >&2; exit 2 ;;
esac
pick_inputs="${PICK_PUBLIC10K_SOURCE:-$PICK_OUTPUT_ROOT/public10k-inputs-fp32}"
[[ "$pick_inputs" == /* ]] || { printf 'PICK_PUBLIC10K_SOURCE must be an absolute path.\n' >&2; exit 2; }
export PICK_TRAIN_GRADIENT_STEPS="${PICK_TRAIN_GRADIENT_STEPS:-10}"
export PICK_TRAIN_LEARNING_RATE="${PICK_TRAIN_LEARNING_RATE:-1e-5}"
# Keep the eight-prompt/four-student budget explicit in every fresh variant.
export PICK_TRAIN_ACCUMULATION_STEPS=8 PICK_TRAIN_STUDENT_BATCH=4
pick_training="${PICK_PUBLIC10K_TRAINING:-$PICK_OUTPUT_ROOT/public10k-$pick_method-g$PICK_TRAIN_GRADIENT_STEPS-lr$PICK_TRAIN_LEARNING_RATE-fp32}"
pick_controls="${PICK_PUBLIC10K_CONTROLS:-$PICK_OUTPUT_ROOT/public10k-backprop-controls}"
[[ "$pick_training" == /* && "$pick_controls" == /* ]] || { printf 'Training and control output paths must be absolute.\n' >&2; exit 2; }
if [[ "$pick_action" == inspect ]]; then
  for pick_path in "$pick_inputs" "$pick_training"; do
    if [[ -f "$pick_path/status.json" ]]; then
      "$PICK_VENV/bin/python" cluster/inspect_run.py "$pick_path"
    else
      printf 'Not available yet: %s/status.json\n' "$pick_path"
    fi
  done
  for pick_steps in 8 10; do
    [[ ! -d "$pick_controls/grad$pick_steps" ]] || "$PICK_VENV/bin/python" cluster/inspect_followups.py --controlled "$pick_controls/grad$pick_steps"
  done
  exit 0
fi
: "${PICK_ACCOUNT:?Set your Slurm account}"
: "${PICK_PARTITION:?Set your Slurm GPU partition}"
[[ -x "$PICK_VENV/bin/python" ]] || { printf 'Prepared Python environment is missing.\n' >&2; exit 1; }
mkdir -p logs
pick_slurm=(--account="$PICK_ACCOUNT" --partition="$PICK_PARTITION" --export=ALL)
submit() {
  local pick_response pick_id
  pick_response=$(sbatch --parsable "${pick_slurm[@]}" "$@") || return
  pick_id="${pick_response%%;*}"
  [[ "$pick_id" =~ ^[0-9]+$ ]] || { printf 'Unexpected sbatch response: %s\n' "$pick_response" >&2; return 1; }
  printf '%s' "$pick_id"
}
if [[ "$pick_action" == prepare ]]; then
  # Stable input bundle; no optimizer job is submitted by this action.
  [[ "$pick_inputs" == "$PICK_OUTPUT_ROOT/public10k-inputs-fp32" ]] || {
    printf 'prepare uses the default inputs bundle. Use PICK_PUBLIC10K_SOURCE only to reuse an existing bundle for later actions.\n' >&2; exit 2;
  }
  export PICK_SOURCE=comparisons
  export PICK_CONFIG="$PICK_REPO_ROOT/distillation/configs/public10k-inputs-fp32.json"
  export PICK_RUN_NAME=public10k-inputs-fp32
  pick_data_id=$(submit --job-name=public10k-data --time=24:00:00 --mem=32G cluster/prepare.sbatch public10k-inputs)
  pick_geometry_id=$(submit --job-name=public10k-geometry --time=24:00:00 --mem=64G \
    --dependency="afterok:$pick_data_id" --kill-on-invalid-dep=yes cluster/gpu.sbatch geometry10k-inputs)
  printf 'Data: %s\nGeometry: %s\nInputs: %s\n' "$pick_data_id" "$pick_geometry_id" "$pick_inputs"
  exit 0
fi
[[ -f "$pick_inputs/geometry.complete" ]] || { printf 'Geometry is not complete: %s\n' "$pick_inputs" >&2; exit 1; }
# Fail before submission if a pilot or an incompatible geometry was selected.
"$PICK_VENV/bin/python" - "$pick_inputs" "$pick_training" "$pick_weight" "$PICK_TRAIN_GRADIENT_STEPS" "$PICK_TRAIN_LEARNING_RATE" "$pick_action" <<'PY'
import json, math, sys
from pathlib import Path
root = Path(sys.argv[1])
try:
    gradient_steps, learning_rate = int(sys.argv[4]), float(sys.argv[5])
except ValueError:
    raise SystemExit('Expected integer gradient steps and a numeric learning rate.')
if not 1 <= gradient_steps <= 10 or not math.isfinite(learning_rate) or learning_rate <= 0:
    raise SystemExit('Gradient steps must be 1..10 and learning rate must be finite and positive.')
request = json.loads((root / 'request.json').read_text())
cfg = json.loads((root / 'resolved-config.json').read_text())
if (request['train_pairs'], request['eval_pairs'], request['eval_samples']) != (10000, 500, 4):
    raise SystemExit('Expected exactly 10,000 training and 500 development comparisons.')
expected = dict(precision='fp32', strict_numerics=True, student_steps=10,
                geometry_anchors='balanced', anchors_per_source=2, rank=64, teacher_samples=2,
                student_resolution=256, student_guidance=7.5, max_grad_norm=1.0,
                prompt_sampling='shuffled_epochs', lora_rank=8, teacher_batch=2)
if any(cfg.get(k) != v for k, v in expected.items()):
    raise SystemExit('Expected the strict-fp32, balanced four-anchor 10k input protocol.')
variant = Path(sys.argv[2]) / 'resolved-config.json'
if sys.argv[6] in ('benchmark', 'train') and variant.is_file():
    saved = json.loads(variant.read_text())
    metadata = json.loads((variant.parent / 'training-variant.json').read_text())
    if Path(metadata['source']).resolve() != root.resolve():
        raise SystemExit('Existing training variant uses a different input bundle.')
    expected = dict(preservation_weight=float(sys.argv[3]), gradient_steps=gradient_steps,
                    learning_rate=learning_rate, student_batch=4, accumulation_steps=8, updates=1250,
                    max_grad_norm=1.0, precision='fp32', strict_numerics=True)
    if any(saved.get(k) != v for k, v in expected.items()):
        raise SystemExit('Existing training settings differ; restore the original exports or choose a fresh training output.')
PY
if [[ "$pick_action" == controls ]]; then
  [[ ! -e "$pick_controls" ]] || { printf 'Control output already exists; inspect it or choose PICK_PUBLIC10K_CONTROLS with a new name.\n' >&2; exit 1; }
  export PICK_DIAGNOSTIC_PRECISION=fp32 PICK_DIAGNOSTIC_STRICT_NUMERICS=1
  export PICK_DIAGNOSTIC_CHECK_FROZEN_UPDATE=1 PICK_DIAGNOSTIC_PROMPTS=4
  export PICK_DIAGNOSTIC_STUDENT_SAMPLES=4 PICK_DIAGNOSTIC_TEACHER_SAMPLES=2
  export PICK_DIAGNOSTIC_UPDATES=20 PICK_DIAGNOSTIC_EVALUATE_EVERY=5 PICK_DIAGNOSTIC_GRADIENT_EVERY=5
  export PICK_DIAGNOSTIC_LEARNING_RATE=1e-5 PICK_DIAGNOSTIC_MAX_GRAD_NORM=1
  export PICK_DIAGNOSTIC_UPDATE_SCALES='1 0.5 0.25 0.1'
  # An inherited diagnostic checkpoint must not change this fresh comparison.
  unset PICK_DIAGNOSTIC_INITIAL_STATE
  export PICK_DIAGNOSTIC_GRADIENT_STEPS=8
  pick_eight_id=$(submit --job-name=public10k-control-g8 --array=1-3%1 --time=04:00:00 --mem=64G \
    cluster/controlled.sbatch "$pick_inputs" "$pick_controls/grad8")
  export PICK_DIAGNOSTIC_GRADIENT_STEPS=10
  pick_ten_id=$(submit --job-name=public10k-control-g10 --array=1-3%1 --time=04:00:00 --mem=64G \
    --dependency="afterok:$pick_eight_id" --kill-on-invalid-dep=yes \
    cluster/controlled.sbatch "$pick_inputs" "$pick_controls/grad10")
  printf '8-step controls: %s\n10-step controls: %s\nControls: %s\n' "$pick_eight_id" "$pick_ten_id" "$pick_controls"
elif [[ "$pick_action" == benchmark ]]; then
  pick_dependency=()
  if [[ ! -f "$pick_training/training-variant.json" ]]; then
    [[ ! -e "$pick_training" ]] || { printf 'Training destination exists but is not a prepared variant: %s\n' "$pick_training" >&2; exit 1; }
    pick_variant_id=$(submit --job-name=public10k-variant --time=04:00:00 --mem=16G \
      cluster/variant_prepare.sbatch "$pick_inputs" "$pick_training" "$pick_weight" 1250)
    pick_dependency=(--dependency="afterok:$pick_variant_id" --kill-on-invalid-dep=yes)
    printf 'Variant preparation: %s\n' "$pick_variant_id"
  fi
  pick_benchmark_id=$(submit --job-name="public10k-$pick_method-benchmark" --time=04:00:00 --mem=64G \
    ${pick_dependency[@]+"${pick_dependency[@]}"} cluster/variant.sbatch "$pick_training" 20)
  printf 'Benchmark: %s\nTraining run: %s\n' "$pick_benchmark_id" "$pick_training"
else
  [[ -f "$pick_training/training-variant.json" ]] || { printf 'Prepare the variant with benchmark first: %s\n' "$pick_training" >&2; exit 1; }
  [[ -f "$pick_training/latest-checkpoint.txt" ]] || { printf 'Finish the 20-update benchmark before submitting the full run.\n' >&2; exit 1; }
  pick_train_id=$(submit --job-name="public10k-$pick_method-train" --time="${PICK_TRAIN_WALLTIME:-3-00:00:00}" --mem=64G \
    cluster/variant.sbatch "$pick_training")
  printf 'Training: %s\nTraining run: %s\n' "$pick_train_id" "$pick_training"
fi
