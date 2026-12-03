#!/usr/bin/env bash
# Diffusion DPO over the same grouped teacher banks as the selected OT experiment.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/public5k64_env.sh"
cd "$PICK_REPO_ROOT"
[[ $# == 1 ]] || { printf 'Usage: bash cluster/public5k64_dpo.sh benchmark|train|evaluate|inspect\n' >&2; exit 2; }
pick_action="$1"
case "$pick_action" in benchmark|train|evaluate|inspect) ;; *) printf 'Unknown action.\n' >&2; exit 2 ;; esac
pick_inputs="$PICK_PUBLIC5K_INPUTS"
pick_beta="${PICK_DPO_BETA:-5000}"
pick_lr="${PICK_DPO_LEARNING_RATE:-1e-5}"
pick_output="${PICK_PUBLIC5K_DPO:-$PICK_OUTPUT_ROOT/$PICK_PUBLIC_PREFIX-dpo-cover-beta$pick_beta-lr$pick_lr$PICK_PUBLIC5K_TAG-fp32}"
pick_evaluations="${PICK_PUBLIC5K_DPO_EVALUATIONS:-$pick_output-checkpoints}"
for pick_path in "$pick_inputs" "$pick_output" "$pick_evaluations"; do
  [[ "$pick_path" == /* ]] || { printf 'All input/output paths must be absolute.\n' >&2; exit 2; }
done
[[ -x "$PICK_VENV/bin/python" ]] || { printf 'Prepared Python environment is missing.\n' >&2; exit 1; }
if [[ "$pick_action" == inspect ]]; then
  "$PICK_VENV/bin/python" - "$pick_output" "$pick_evaluations" <<'PY'
import json, math, os, statistics, sys
from pathlib import Path
root, evaluations = map(Path, sys.argv[1:])
for name in ('status.json', 'dpo-config.json'):
    path = root / name
    if not path.exists():
        print('Not available yet:', path)
        continue
    record = json.loads(path.read_text())
    if name == 'dpo-config.json':
        record = {key: record.get(key) for key in ('method', 'pairing_policy', 'train_prompts',
            'heldout_prompts', 'eligible_pairs', 'unique_training_images', 'image_appearances',
            'repeated_image_appearances', 'beta', 'pairing_summary', 'config')}
    print(name, json.dumps(record, indent=2))
log = root / 'train.jsonl'
if log.exists():
    records = []
    for line in log.read_text().splitlines():
        try:
            records.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    times = [r['step_seconds'] for r in records[-20:] if isinstance(r.get('step_seconds'), (float,int))
             and math.isfinite(r['step_seconds']) and r['step_seconds'] > 0]
    last = max((r['step'] for r in records), default=0)
    median = statistics.median(times) if times else None
    updates = int(os.environ['PICK_PUBLIC_UPDATES'])
    print('Runtime:', json.dumps(dict(logged_updates=last, configured_updates=updates,
        recent_median_seconds_per_update=median,
        remaining_training_hours=max(0,updates-last)*median/3600 if median is not None else None,
        note='Excludes preparation, checkpoint I/O, queueing and evaluation. Resume uses the latest saved checkpoint.')))
trajectory = evaluations / 'trajectory.json'
if trajectory.exists():
    result = json.loads(trajectory.read_text())
    print('Evaluation:', result['status'])
    for item in result['evaluations']:
        print('Step', item['step'], 'PickScore gain:', item['metrics']['pickscore_gain'])
PY
  exit 0
fi
: "${PICK_ACCOUNT:?Set your Slurm account}"
: "${PICK_PARTITION:?Set your Slurm partition}"
"$PICK_VENV/bin/python" - "$pick_inputs" "$pick_output" "$pick_evaluations" "$pick_action" "$pick_beta" "$pick_lr" <<'PY'
import json, math, os, sys
from pathlib import Path
source, root, evaluations = [Path(x).resolve() for x in sys.argv[1:4]]
action, beta, lr = sys.argv[4], float(sys.argv[5]), float(sys.argv[6])
train_prompts = int(os.environ['PICK_PUBLIC_TRAIN_PROMPTS'])
eval_prompts = int(os.environ['PICK_PUBLIC_EVAL_PROMPTS'])
updates = int(os.environ['PICK_PUBLIC_UPDATES'])
accumulation = int(os.environ['PICK_PUBLIC_ACCUMULATION_STEPS'])
benchmark = int(os.environ['PICK_BENCHMARK_UPDATES'])
if any(not math.isfinite(v) or v <= 0 for v in (beta,lr)):
    raise SystemExit('DPO beta and learning rate must be finite and positive.')
for a,b in ((source,root),(source,evaluations),(root,evaluations)):
    if a.is_relative_to(b) or b.is_relative_to(a):
        raise SystemExit('Inputs, DPO run and evaluations must be separate directories.')
if not (source / 'geometry.complete').exists():
    raise SystemExit('Complete the selected shared 64-anchor inputs before submitting DPO.')
cfg = json.loads((source / 'resolved-config.json').read_text())
request = json.loads((source / 'request.json').read_text())
expected = dict(geometry_anchors='balanced_fill', geometry_anchor_total=64,
    variable_teacher_samples=True, min_teacher_samples=int(os.environ['PICK_PUBLIC5K_MIN_TEACHER_IMAGES']), teacher_samples=32,
    precision='fp32', strict_numerics=True, student_resolution=256, student_steps=10,
    student_guidance=7.5, lora_rank=8, max_grad_norm=1., prompt_sampling='shuffled_epochs',
    accumulation_steps=accumulation, updates=updates, checkpoint_every=200)
if any(cfg.get(k) != v for k,v in expected.items()) or (
        request['train_pairs'],request['eval_pairs'],request['eval_samples']) != (train_prompts,eval_prompts,4):
    raise SystemExit(f'Expected shared strict-FP32 {train_prompts}/{eval_prompts} grouped inputs and matched 256px evaluation.')
if cfg.get('teacher_image_policy', 'native') != os.environ['PICK_PUBLIC5K_TEACHER_POLICY']:
    raise SystemExit('Source teacher-image preprocessing differs from the selected experiment policy.')
prepared = root / 'dpo-config.json'
if root.exists() and not prepared.exists():
    raise SystemExit('DPO output exists without a prepared configuration; choose a fresh output.')
if prepared.exists():
    record = json.loads(prepared.read_text())
    required = dict(updates=updates,accumulation_steps=accumulation,checkpoint_every=200,learning_rate=lr,
        precision='fp32',strict_numerics=True,student_resolution=256,student_steps=10,
        student_guidance=7.5,max_grad_norm=1.,prompt_sampling='shuffled_epochs',
        min_teacher_samples=int(os.environ['PICK_PUBLIC5K_MIN_TEACHER_IMAGES']),
        teacher_image_policy=os.environ['PICK_PUBLIC5K_TEACHER_POLICY'])
    if (record.get('schema_version') != 3 or record.get('pairing_policy') != 'bank_cover'
            or record.get('preference_source') != 'pickscore' or record.get('beta') != beta
            or (record.get('train_prompts'), record.get('heldout_prompts')) != (train_prompts, eval_prompts)
            or Path(record['source_run']).resolve() != source
            or any(record['config'].get(k) != v for k,v in required.items())):
        raise SystemExit('Existing DPO settings differ; use a new output for a different configuration.')
if action in ('train','evaluate'):
    if not prepared.exists() or not (root/'latest-checkpoint.txt').exists():
        raise SystemExit(f'Complete the {benchmark}-update DPO benchmark first.')
    from distillation.dpo import verify_checkpoint
    latest = Path((root/'latest-checkpoint.txt').read_text().strip()).resolve()
    if latest.parent != root:
        raise SystemExit('Latest checkpoint must be directly inside this DPO run.')
    verify_checkpoint(latest, record, require_state=True)
    receipt = json.loads((latest/'dpo-checkpoint.json').read_text())
    if not benchmark <= receipt['step'] <= updates:
        raise SystemExit(f'A resumable checkpoint at update {benchmark} or later is required.')
    if action == 'evaluate' and receipt['step'] < min(200, updates):
        raise SystemExit(f'Trajectory evaluation starts at checkpoint {min(200, updates)}.')
print(f'DPO: same {train_prompts:,} prompts and all decoded SDXL images; cover pairs; {accumulation} prompt groups/update; {updates} updates; beta={beta}')
PY
mkdir -p logs
pick_time="${PICK_DPO_WALLTIME:-3-00:00:00}"
[[ "$pick_action" != benchmark ]] || pick_time="${PICK_DPO_BENCHMARK_WALLTIME:-08:00:00}"
[[ "$pick_action" != evaluate ]] || pick_time="${PICK_DPO_EVAL_WALLTIME:-24:00:00}"
pick_response=$(sbatch --parsable --account="$PICK_ACCOUNT" --partition="$PICK_PARTITION" \
  --export=ALL "${pick_public5k_gpu_args[@]}" --job-name="$PICK_PUBLIC_PREFIX-dpo-$pick_action" --time="$pick_time" --mem=96G \
  cluster/dpo_public5k64.sbatch "$pick_inputs" "$pick_output" "$pick_action" "$pick_beta" "$pick_lr" "$pick_evaluations")
pick_id="${pick_response%%;*}"
[[ "$pick_id" =~ ^[0-9]+$ ]] || { printf 'Invalid sbatch response: %s\n' "$pick_response" >&2; exit 1; }
printf 'DPO %s: %s\nTraining: %s\nEvaluations: %s\n' "$pick_action" "$pick_id" "$pick_output" "$pick_evaluations"
