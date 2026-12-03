#!/usr/bin/env bash
# Submit the grouped public-image experiment from an authenticated terminal.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/public5k64_env.sh"
cd "$PICK_REPO_ROOT"
[[ $# -ge 1 && $# -le 2 ]] || { printf 'Usage: bash cluster/public5k64.sh prepare|geometry|benchmark|train|evaluate|inspect [pres1e-2|pres5e-3]\nLegacy explicit methods: matching|pres1e-3\n' >&2; exit 2; }
pick_action="$1"
pick_method="${2:-pres1e-2}"
case "$pick_action" in prepare|geometry|benchmark|train|evaluate|inspect) ;; *) printf 'Unknown action.\n' >&2; exit 2 ;; esac
case "$pick_method" in
  pres1e-2) pick_weight=0.01 ;;
  pres5e-3) pick_weight=0.005 ;;
  matching) pick_weight=0 ;;
  pres1e-3) pick_weight=0.001 ;;
  *) printf 'Expected pres1e-2 or pres5e-3 (legacy: matching or pres1e-3).\n' >&2; exit 2 ;;
esac
pick_training="${PICK_PUBLIC5K_TRAINING:-$PICK_OUTPUT_ROOT/$PICK_PUBLIC_PREFIX-$pick_method${PICK_PUBLIC5K_TAG}-fp32}"
pick_evaluations="${PICK_PUBLIC5K_EVALUATIONS:-$PICK_OUTPUT_ROOT/$PICK_PUBLIC_PREFIX-$pick_method${PICK_PUBLIC5K_TAG}-checkpoints}"
for pick_path in "$PICK_PUBLIC5K_BANK" "$PICK_PUBLIC5K_MATERIALIZED" "$PICK_PUBLIC5K_INPUTS" "$pick_training" "$pick_evaluations"; do
  [[ "$pick_path" == /* ]] || { printf 'Output paths must be absolute.\n' >&2; exit 2; }
done
[[ -x "$PICK_VENV/bin/python" ]] || { printf 'Prepared Python environment is missing.\n' >&2; exit 1; }
if [[ "$pick_action" == inspect ]]; then
  pick_reports=("$PICK_PUBLIC5K_BANK/plan-report.json" "$PICK_PUBLIC5K_MATERIALIZED/materialization-report.json")
  [[ "$PICK_PUBLIC_TRAIN_PROMPTS" == 5000 ]] || pick_reports=("$PICK_PUBLIC5K_INPUTS/subset-report.json")
  for pick_path in "${pick_reports[@]}"; do
    [[ ! -f "$pick_path" ]] || "$PICK_VENV/bin/python" -m json.tool "$pick_path"
  done
  for pick_path in "$PICK_PUBLIC5K_INPUTS" "$pick_training"; do
    if [[ -f "$pick_path/status.json" ]]; then
      "$PICK_VENV/bin/python" cluster/inspect_run.py "$pick_path"
    else
      printf 'Not available yet: %s/status.json\n' "$pick_path"
    fi
  done
  if [[ -f "$pick_training/train.jsonl" ]]; then
    "$PICK_VENV/bin/python" - "$pick_training" <<'PY'
import json, math, statistics, sys
from pathlib import Path
root = Path(sys.argv[1])
records, incomplete_lines = [], 0
for line in (root / 'train.jsonl').read_text().splitlines():
    if not line.strip():
        continue
    try:
        records.append(json.loads(line))
    except json.JSONDecodeError:
        incomplete_lines += 1
cfg = json.loads((root / 'resolved-config.json').read_text())
latest_step = None
latest = root / 'latest-checkpoint.txt'
if latest.exists():
    checkpoint = Path(latest.read_text().strip())
    if not checkpoint.is_absolute():
        checkpoint = root / checkpoint
    receipt = checkpoint / 'checkpoint-integrity.json'
    if receipt.exists():
        latest_step = json.loads(receipt.read_text()).get('step')
last = max((row['step'] for row in records), default=0)
timings = [row['step_seconds'] for row in records[-20:]
           if isinstance(row.get('step_seconds'), (float, int))
           and math.isfinite(row['step_seconds']) and row['step_seconds'] > 0]
median = statistics.median(timings) if timings else None
remaining = max(0, cfg['updates'] - last)
print(json.dumps(dict(training_runtime=dict(
    logged_updates=last, configured_updates=cfg['updates'],
    latest_checkpoint_update=latest_step, recent_timing_observations=len(timings),
    recent_median_seconds_per_update=median, remaining_updates=remaining,
    estimated_remaining_training_hours=remaining * median / 3600 if median is not None else None,
    incomplete_log_lines=incomplete_lines,
    estimate_note='Excludes queue time, geometry, evaluation and checkpoint overhead; extrapolates recent prompt-image counts. Interrupted runs resume from the latest verified checkpoint, which may precede the last log.')), indent=2))
PY
  fi
  exit 0
fi
: "${PICK_ACCOUNT:?Set your Slurm account}"
: "${PICK_PARTITION:?Set your Slurm partition}"
mkdir -p logs
submit() {
  local pick_response pick_id
  pick_response=$(sbatch --parsable --account="$PICK_ACCOUNT" --partition="$PICK_PARTITION" --export=ALL "$@") || return
  pick_id="${pick_response%%;*}"
  [[ "$pick_id" =~ ^[0-9]+$ ]] || { printf 'Invalid sbatch response: %s\n' "$pick_response" >&2; return 1; }
  printf '%s' "$pick_id"
}
if [[ "$pick_action" == prepare ]]; then
  [[ "$PICK_PUBLIC_TRAIN_PROMPTS" == 5000 ]] || {
    printf 'Prepare the selected prompt subset with the reduction workflow, then use geometry.\n' >&2; exit 1;
  }
  [[ -f "$PICK_PUBLIC5K_BANK/plan-report.json" ]] || { printf 'Transfer the prepared metadata plan into %s first.\n' "$PICK_PUBLIC5K_BANK" >&2; exit 1; }
  "$PICK_VENV/bin/python" - "$PICK_PUBLIC5K_BANK" <<'PY'
import json, sys
from pathlib import Path
from distillation.public_banks import file_sha, request_settings
root = Path(sys.argv[1])
report = json.loads((root / 'plan-report.json').read_text())
expected = request_settings()
expected.pop('test_prompts')  # A separately reserved final-test bank is allowed.
if any(report.get('request', {}).get(k) != v for k, v in expected.items()):
    raise SystemExit('Metadata plan is not the pinned 5k/500, 16..32 SDXL-image protocol.')
for name in ('banks-plan.jsonl', 'original-pairs-plan.jsonl', 'source-index.json'):
    if not (root / name).is_file() or report.get('files', {}).get(name) != file_sha(root / name):
        raise SystemExit(f'Metadata plan is missing or changed: {name}. Transfer the complete plan first.')
PY
  pick_data=$(submit --job-name="$PICK_PUBLIC_PREFIX-data" --time="${PICK_DATA_WALLTIME:-2-00:00:00}" cluster/public5k64_prepare.sbatch)
  pick_geometry=$(submit "${pick_public5k_gpu_args[@]}" --job-name="$PICK_PUBLIC_PREFIX-geometry" --time="${PICK_GEOMETRY_WALLTIME:-3-00:00:00}" \
    --dependency="afterok:$pick_data" --kill-on-invalid-dep=yes cluster/public5k64_gpu.sbatch geometry)
  printf 'Data: %s\nGeometry: %s\nInputs: %s\n' "$pick_data" "$pick_geometry" "$PICK_PUBLIC5K_INPUTS"
  exit 0
fi
if [[ "$pick_action" == geometry ]]; then
  [[ -f "$PICK_PUBLIC5K_INPUTS/prepared-models.json" ]] || { printf 'Complete CPU preparation first.\n' >&2; exit 1; }
  "$PICK_VENV/bin/python" - "$PICK_PUBLIC5K_INPUTS" "$PICK_PUBLIC5K_MIN_TEACHER_IMAGES" <<'PY'
import json, os, sys
from pathlib import Path
root = Path(sys.argv[1])
cfg = json.loads((root / 'resolved-config.json').read_text())
if cfg.get('min_teacher_samples') != int(sys.argv[2]):
    raise SystemExit('Prepared input minimum teacher count differs from the selected experiment profile.')
request = json.loads((root / 'request.json').read_text())
if (request.get('train_pairs'), request.get('eval_pairs'), request.get('eval_samples'), cfg.get('updates')) != (
        int(os.environ['PICK_PUBLIC_TRAIN_PROMPTS']), int(os.environ['PICK_PUBLIC_EVAL_PROMPTS']), 4, int(os.environ['PICK_PUBLIC_UPDATES'])):
    raise SystemExit('Prepared prompt counts or update budget differ from the selected experiment profile.')
PY
  pick_id=$(submit "${pick_public5k_gpu_args[@]}" --job-name="$PICK_PUBLIC_PREFIX-geometry" --time="${PICK_GEOMETRY_WALLTIME:-3-00:00:00}" cluster/public5k64_gpu.sbatch geometry)
  printf 'Geometry: %s\n' "$pick_id"
  exit 0
fi
[[ -f "$PICK_PUBLIC5K_INPUTS/geometry.complete" ]] || { printf 'Complete the new 64-anchor geometry first.\n' >&2; exit 1; }
"$PICK_VENV/bin/python" - "$PICK_PUBLIC5K_INPUTS" "$pick_training" "$pick_weight" "$PICK_PUBLIC5K_TEACHER_POLICY" "$PICK_PUBLIC5K_MIN_TEACHER_IMAGES" <<'PY'
import json, os, sys
from pathlib import Path
train_prompts = int(os.environ['PICK_PUBLIC_TRAIN_PROMPTS'])
eval_prompts = int(os.environ['PICK_PUBLIC_EVAL_PROMPTS'])
updates = int(os.environ['PICK_PUBLIC_UPDATES'])
root, training = map(Path, sys.argv[1:3])
cfg = json.loads((root / 'resolved-config.json').read_text())
cfg.setdefault('teacher_image_policy', 'native')
request = json.loads((root / 'request.json').read_text())
expected = dict(teacher_samples=32, min_teacher_samples=int(sys.argv[5]), variable_teacher_samples=True,
    geometry_anchors='balanced_fill', geometry_anchor_total=64, ot_sample_policy='match_teacher',
    precision='fp32', strict_numerics=True, student_resolution=256, student_steps=10,
    gradient_steps=10, student_guidance=7.5, rank=64, lora_rank=8,
    learning_rate=1e-5, max_grad_norm=1., accumulation_steps=int(os.environ['PICK_PUBLIC_ACCUMULATION_STEPS']),
    prompt_sampling='shuffled_epochs', updates=updates, checkpoint_every=200,
    teacher_image_policy=sys.argv[4])
if any(cfg.get(k) != v for k, v in expected.items()) or (
        request['train_pairs'], request['eval_pairs'], request['eval_samples']) != (train_prompts, eval_prompts, 4):
    raise SystemExit(f'Input bundle is not the {train_prompts}-prompt/64-anchor experiment protocol.')
if training.exists():
    metadata = json.loads((training / 'training-variant.json').read_text())
    saved = json.loads((training / 'resolved-config.json').read_text())
    saved.setdefault('teacher_image_policy', 'native')
    if Path(metadata['source']).resolve() != root.resolve() or any(saved.get(k) != v for k,v in expected.items()):
        raise SystemExit('Existing variant differs from these inputs/settings; use a new output.')
    if saved['preservation_weight'] != float(sys.argv[3]):
        raise SystemExit('Existing variant has a different preservation weight.')
PY
if [[ "$pick_action" == benchmark ]]; then
  pick_dependency=()
  if [[ ! -f "$pick_training/training-variant.json" ]]; then
    export PICK_TRAIN_LEARNING_RATE=1e-5 PICK_TRAIN_GRADIENT_STEPS=10
    export PICK_TRAIN_STUDENT_BATCH=32 PICK_TRAIN_ACCUMULATION_STEPS="$PICK_PUBLIC_ACCUMULATION_STEPS" PICK_TRAIN_LINK_INPUTS=1
    pick_variant=$(submit --job-name="$PICK_PUBLIC_PREFIX-variant" --time=04:00:00 --mem=32G \
      cluster/variant_prepare.sbatch "$PICK_PUBLIC5K_INPUTS" "$pick_training" "$pick_weight" "$PICK_PUBLIC_UPDATES")
    pick_dependency=(--dependency="afterok:$pick_variant" --kill-on-invalid-dep=yes)
    printf 'Variant preparation: %s\n' "$pick_variant"
  fi
  pick_id=$(submit "${pick_public5k_gpu_args[@]}" --job-name="$PICK_PUBLIC_PREFIX-$pick_method-benchmark" --time="${PICK_BENCHMARK_WALLTIME:-12:00:00}" --mem=96G \
    ${pick_dependency[@]+"${pick_dependency[@]}"} cluster/variant.sbatch "$pick_training" "$PICK_BENCHMARK_UPDATES")
  printf 'Benchmark: %s\nTraining: %s\n' "$pick_id" "$pick_training"
elif [[ "$pick_action" == train ]]; then
  [[ -f "$pick_training/latest-checkpoint.txt" ]] || { printf 'Finish the %s-update benchmark first.\n' "$PICK_BENCHMARK_UPDATES" >&2; exit 1; }
  "$PICK_VENV/bin/python" - "$pick_training" <<'PY'
import json, os, re, sys
from pathlib import Path
from distillation.integrity import verify_receipt
root = Path(sys.argv[1]).resolve()
checkpoint = Path((root / 'latest-checkpoint.txt').read_text().strip())
checkpoint = (checkpoint if checkpoint.is_absolute() else root / checkpoint).resolve()
if not checkpoint.is_relative_to(root):
    raise SystemExit('Latest checkpoint must belong to this training variant.')
verify_receipt(checkpoint, 'checkpoint-integrity.json', required=(
    'training-state.pt', 'config.json', 'pytorch_lora_weights.safetensors'), allow_missing=False)
receipt = json.loads((checkpoint / 'checkpoint-integrity.json').read_text())
step = receipt.get('step')
match = re.fullmatch(r'checkpoint-(\d+)', checkpoint.name)
benchmark = int(os.environ['PICK_BENCHMARK_UPDATES'])
if type(step) is not int or not benchmark <= step <= int(os.environ['PICK_PUBLIC_UPDATES']) or match is None or int(match.group(1)) != step:
    raise SystemExit(f'Finish the {benchmark}-update benchmark first; expected a verified checkpoint at update {benchmark} or later.')
PY
  pick_id=$(submit "${pick_public5k_gpu_args[@]}" --job-name="$PICK_PUBLIC_PREFIX-$pick_method-train" --time="${PICK_TRAIN_WALLTIME:-7-00:00:00}" --mem=96G \
    cluster/variant.sbatch "$pick_training")
  printf 'Training: %s\n' "$pick_id"
else
  [[ -f "$pick_training/latest-checkpoint.txt" ]] || { printf 'No saved training checkpoints.\n' >&2; exit 1; }
  pick_id=$(submit "${pick_public5k_gpu_args[@]}" --job-name="$PICK_PUBLIC_PREFIX-$pick_method-eval" --time="${PICK_EVAL_WALLTIME:-24:00:00}" \
    cluster/public5k64_gpu.sbatch evaluate "$pick_training" "$pick_evaluations")
  printf 'Checkpoint evaluations: %s\nResults: %s\n' "$pick_id" "$pick_evaluations"
fi
