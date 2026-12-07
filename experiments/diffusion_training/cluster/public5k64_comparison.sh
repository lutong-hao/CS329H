#!/usr/bin/env bash
# Coordinate timing and matched checkpoint plots; full training is an explicit action.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/public5k64_env.sh"
cd "$PICK_REPO_ROOT"
[[ $# == 1 ]] || { printf 'Usage: bash cluster/public5k64_comparison.sh benchmark|timing|train|train1000|train2000|train5000|evaluate|plot|inspect\n' >&2; exit 2; }
pick_action="$1"
if [[ "$pick_action" == train1000 && "$PICK_PUBLIC_TRAIN_PROMPTS" != 1000 || "$pick_action" == train2000 && "$PICK_PUBLIC_TRAIN_PROMPTS" != 2000 || "$pick_action" == train5000 && "$PICK_PUBLIC_TRAIN_PROMPTS" != 5000 ]]; then
  printf 'The requested train action differs from PICK_PUBLIC_TRAIN_PROMPTS.\n' >&2; exit 2
fi
case "$pick_action" in benchmark|timing|train|train1000|train2000|train5000|evaluate|plot|inspect) ;; *) exit 2 ;; esac
[[ -z "${PICK_PUBLIC5K_TRAINING:-}" && -z "${PICK_PUBLIC5K_EVALUATIONS:-}" ]] || {
  printf 'Unset single-arm output overrides before using the three-arm coordinator.\n' >&2; exit 2;
}
[[ "$PICK_PUBLIC5K_TEACHER_POLICY" == student_resolution ]] || {
  printf 'The matched comparison requires the shared student_resolution teacher crop.\n' >&2; exit 2;
}
pick_runs=(
  "$PICK_OUTPUT_ROOT/$PICK_PUBLIC_PREFIX-pres1e-2${PICK_PUBLIC5K_TAG}-fp32"
  "$PICK_OUTPUT_ROOT/$PICK_PUBLIC_PREFIX-pres5e-3${PICK_PUBLIC5K_TAG}-fp32"
  "${PICK_PUBLIC5K_DPO:-$PICK_OUTPUT_ROOT/$PICK_PUBLIC_PREFIX-dpo-cover-beta${PICK_DPO_BETA:-5000}-lr${PICK_DPO_LEARNING_RATE:-1e-5}${PICK_PUBLIC5K_TAG}-fp32}"
)
pick_benchmarks=("${pick_runs[0]}-benchmark-evaluation" "${pick_runs[1]}-benchmark-evaluation" "${pick_runs[2]}-benchmark-evaluation")
pick_evaluations=(
  "$PICK_OUTPUT_ROOT/$PICK_PUBLIC_PREFIX-pres1e-2${PICK_PUBLIC5K_TAG}-checkpoints"
  "$PICK_OUTPUT_ROOT/$PICK_PUBLIC_PREFIX-pres5e-3${PICK_PUBLIC5K_TAG}-checkpoints"
  "${PICK_PUBLIC5K_DPO_EVALUATIONS:-${pick_runs[2]}-checkpoints}"
)
if [[ "$pick_action" == timing ]]; then
  exec "$PICK_VENV/bin/python" cluster/estimate_public5k_runtime.py \
    --runs "${pick_runs[@]}" --evaluation-benchmarks "${pick_benchmarks[@]}" \
    --timing-root "$PICK_OUTPUT_ROOT/experiment-timings" --train-prompts "$PICK_PUBLIC_TRAIN_PROMPTS" --eval-prompts "$PICK_PUBLIC_EVAL_PROMPTS" --benchmark-updates "$PICK_BENCHMARK_UPDATES"
elif [[ "$pick_action" == plot ]]; then
  : "${PICK_ACCOUNT:?Set your Slurm account}"
  : "${PICK_PARTITION:?Set your Slurm partition}"
  mkdir -p logs
  exec sbatch --account="$PICK_ACCOUNT" --partition="$PICK_PARTITION" --export=ALL \
    cluster/plot_comparison.sbatch "${pick_evaluations[@]}" \
    "${PICK_COMPARISON_PLOTS:-$PICK_OUTPUT_ROOT/$PICK_PUBLIC_PREFIX-comparison${PICK_PUBLIC5K_TAG}}"
elif [[ "$pick_action" == inspect ]]; then
  bash cluster/public5k64.sh inspect pres1e-2
  bash cluster/public5k64.sh inspect pres5e-3
  exec bash cluster/public5k64_dpo.sh inspect
fi
: "${PICK_ACCOUNT:?Set your Slurm account}"
: "${PICK_PARTITION:?Set your Slurm partition}"
[[ -f "$PICK_PUBLIC5K_INPUTS/geometry.complete" ]] || {
  printf 'Wait for shared geometry to finish before benchmarking or training.\n' >&2; exit 1;
}
mkdir -p logs
if [[ "$pick_action" == benchmark ]]; then
  # Only short training and the selected benchmark checkpoint evaluation are submitted. No full runs.
  for pick_index in 0 1 2; do
    if [[ "$pick_index" == 2 ]]; then
      pick_submission=$(bash cluster/public5k64_dpo.sh benchmark)
      pick_label='DPO benchmark: '
      pick_method=diffusion_dpo
    else
      pick_arm=pres1e-2
      [[ "$pick_index" != 1 ]] || pick_arm=pres5e-3
      pick_submission=$(bash cluster/public5k64.sh benchmark "$pick_arm")
      pick_label='Benchmark: '
      pick_method=ot
    fi
    printf '%s\n' "$pick_submission"
    pick_id=''
    while IFS= read -r pick_line; do
      [[ "$pick_line" != "$pick_label"* ]] || pick_id="${pick_line#"$pick_label"}"
    done <<< "$pick_submission"
    [[ "$pick_id" =~ ^[0-9]+$ ]] || { printf 'Could not read submitted benchmark job ID; inspect the jobs already listed.\n' >&2; exit 1; }
    pick_response=$(sbatch --parsable --account="$PICK_ACCOUNT" --partition="$PICK_PARTITION" \
      --export=ALL "${pick_public5k_gpu_args[@]}" --job-name="$PICK_PUBLIC_PREFIX-eval$PICK_BENCHMARK_UPDATES-$pick_index" \
      --time="${PICK_BENCHMARK_EVAL_WALLTIME:-12:00:00}" --dependency="afterok:$pick_id" \
      --kill-on-invalid-dep=yes cluster/checkpoint_benchmark.sbatch \
      "$PICK_PUBLIC5K_INPUTS" "${pick_runs[$pick_index]}" "${pick_benchmarks[$pick_index]}" "$pick_method")
    pick_evaluation_id="${pick_response%%;*}"
    [[ "$pick_evaluation_id" =~ ^[0-9]+$ ]] || { printf 'Invalid evaluation submission response.\n' >&2; exit 1; }
    printf 'Checkpoint-%s evaluation: %s\n' "$PICK_BENCHMARK_UPDATES" "$pick_evaluation_id"
  done
  printf 'Only timing benchmarks submitted for %s training prompts. Review the timing report before full training.\n' "$PICK_PUBLIC_TRAIN_PROMPTS"
elif [[ "$pick_action" == train || "$pick_action" == train1000 || "$pick_action" == train2000 || "$pick_action" == train5000 ]]; then
  "$PICK_VENV/bin/python" - "$PICK_PUBLIC5K_INPUTS" "${pick_runs[@]}" "${pick_benchmarks[@]}" <<'PY'
import json, os, sys
from pathlib import Path
source = Path(sys.argv[1]).resolve()
runs = list(map(Path, sys.argv[2:5]))
benchmark = int(os.environ['PICK_BENCHMARK_UPDATES'])
for run, directory in zip(runs, map(Path, sys.argv[5:])):
    path = directory / 'trajectory.json'
    request_path = directory / 'trajectory-request.json'
    if not path.is_file() or not request_path.is_file():
        raise SystemExit(f'Finish the three checkpoint-{benchmark} evaluation benchmarks and review timings first.')
    request, trajectory = json.loads(request_path.read_text()), json.loads(path.read_text())
    evaluations = trajectory.get('evaluations', [])
    checkpoint = (run / f'checkpoint-{benchmark:06d}').resolve()
    if (trajectory.get('status') != 'complete' or request.get('steps') != [benchmark]
            or Path(request.get('run', '')).resolve() != run.resolve()
            or Path(request.get('source', '')).resolve() != source
            or request.get('every') is not None or len(evaluations) != 1
            or evaluations[0].get('step') != benchmark
            or Path(evaluations[0].get('checkpoint', '')).resolve() != checkpoint):
        raise SystemExit(f'Benchmark evaluation must belong to this run/source at exactly checkpoint {benchmark}; old or different-step results cannot authorize full training.')
PY
  bash cluster/public5k64.sh train pres1e-2
  bash cluster/public5k64.sh train pres5e-3
  bash cluster/public5k64_dpo.sh train
elif [[ "$pick_action" == evaluate ]]; then
  "$PICK_VENV/bin/python" - "${pick_runs[@]}" <<'PY'
import json, os, sys
from pathlib import Path
from distillation.integrity import verify_receipt
updates = int(os.environ['PICK_PUBLIC_UPDATES'])
for directory in sys.argv[1:]:
    root = Path(directory)
    status = root / 'status.json'
    checkpoint = root / f'checkpoint-{updates:06d}'
    if (not status.is_file() or json.loads(status.read_text()).get('status')
            not in ('complete', 'ready_for_evaluation') or not checkpoint.is_dir()):
        raise SystemExit(f'Wait for all three full {updates}-update runs to finish before the full comparison evaluation.')
    verify_receipt(checkpoint, 'checkpoint-integrity.json', required=(
        'pytorch_lora_weights.safetensors', 'training-state.pt', 'config.json'), allow_missing=False)
    if json.loads((checkpoint / 'checkpoint-integrity.json').read_text()).get('step') != updates:
        raise SystemExit(f'Final checkpoint receipt does not record update {updates}.')
PY
  bash cluster/public5k64.sh evaluate pres1e-2
  bash cluster/public5k64.sh evaluate pres5e-3
  bash cluster/public5k64_dpo.sh evaluate
fi
