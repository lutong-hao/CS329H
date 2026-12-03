#!/usr/bin/env bash
# Matched PickScore-labeled Diffusion-DPO on the shared public 10k input bank.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
cd "$PICK_REPO_ROOT"
if [[ $# != 1 ]]; then
  printf 'Usage: bash cluster/public10k_dpo.sh benchmark|train|inspect\n' >&2
  exit 2
fi
pick_action="$1"
case "$pick_action" in benchmark|train|inspect) ;;
  *) printf 'Expected benchmark, train or inspect.\n' >&2; exit 2 ;;
esac
pick_inputs="${PICK_PUBLIC10K_SOURCE:-$PICK_OUTPUT_ROOT/public10k-inputs-fp32}"
pick_beta="${PICK_DPO_BETA:-5000}"
pick_lr="${PICK_DPO_LEARNING_RATE:-1e-5}"
pick_output="${PICK_PUBLIC10K_DPO:-$PICK_OUTPUT_ROOT/public10k-dpo-pickscore-beta$pick_beta-lr$pick_lr-fp32}"
[[ "$pick_inputs" == /* && "$pick_output" == /* ]] || {
  printf 'Source and DPO output paths must be absolute.\n' >&2; exit 2;
}
[[ -x "$PICK_VENV/bin/python" ]] || { printf 'Prepared Python environment is missing.\n' >&2; exit 1; }
if [[ "$pick_action" == inspect ]]; then
  "$PICK_VENV/bin/python" cluster/inspect_followups.py --dpo "$pick_output"
  "$PICK_VENV/bin/python" - "$pick_output" <<'PY'
import json, statistics, sys
from pathlib import Path
root = Path(sys.argv[1])
config = root / 'dpo-config.json'
if config.exists():
    record = json.loads(config.read_text())
    print('DPO settings:', json.dumps({k: record.get(k) for k in
        ('method', 'preference_source', 'train_pairs', 'heldout_pairs', 'eligible_pairs', 'tied_pairs', 'beta')}))
    print('Training settings:', json.dumps({k: record['config'][k] for k in
        ('updates', 'accumulation_steps', 'learning_rate', 'max_grad_norm', 'student_resolution',
         'student_steps', 'student_guidance', 'precision', 'prompt_sampling')}))
log = root / 'train.jsonl'
if log.exists():
    rows = [json.loads(line) for line in log.read_text().splitlines() if line.strip()]
    if rows:
        seconds = statistics.mean(row['step_seconds'] for row in rows[-20:])
        print('Progress:', json.dumps(dict(updates=rows[-1]['step'], seconds_per_update=seconds,
            estimated_remaining_training_hours=max(0, 1250 - rows[-1]['step']) * seconds / 3600,
            maximum_training_cuda_gib=max(row['peak_cuda_gib'] for row in rows),
            note='Training estimate excludes queueing and final 500-prompt evaluation.')))
PY
  exit 0
fi
: "${PICK_ACCOUNT:?Set your Slurm account}"
: "${PICK_PARTITION:?Set your Slurm GPU partition}"
"$PICK_VENV/bin/python" - "$pick_inputs" "$pick_output" "$pick_beta" "$pick_lr" "$pick_action" <<'PY'
import json, math, sys
from pathlib import Path
source, output = (Path(value).resolve() for value in sys.argv[1:3])
try:
    beta, lr = map(float, sys.argv[3:5])
except ValueError:
    raise SystemExit('DPO beta and learning rate must be numeric.')
if any(not math.isfinite(value) or value <= 0 for value in (beta, lr)):
    raise SystemExit('DPO beta and learning rate must be finite and positive.')
if output == source or output.is_relative_to(source) or source.is_relative_to(output):
    raise SystemExit('DPO output must be separate from the shared inputs.')
if not (source / 'geometry.complete').is_file():
    raise SystemExit('Finish shared public10k geometry and inspect it before DPO submission.')
request = json.loads((source / 'request.json').read_text())
config = json.loads((source / 'resolved-config.json').read_text())
audit = json.loads((source / 'data-audit.json').read_text())
if (request['train_pairs'], request['eval_pairs'], request['eval_samples']) != (10000, 500, 4):
    raise SystemExit('Expected exactly 10,000 training / 500 development pairs and four evaluation samples.')
if audit['status'] != 'complete' or audit['selection']['counts'] != dict(train=10000, heldout=500):
    raise SystemExit('The shared public data audit must be complete with exact quotas.')
expected = dict(precision='fp32', strict_numerics=True, student_resolution=256, student_steps=10,
    student_guidance=7.5, lora_rank=8, max_grad_norm=1.0, prompt_sampling='shuffled_epochs',
    geometry_anchors='balanced', anchors_per_source=2, rank=64, teacher_samples=2)
if any(config.get(key) != value for key, value in expected.items()):
    raise SystemExit('Expected the shared strict-fp32, 256px, rank8, balanced public10k input protocol.')
prepared = output / 'dpo-config.json'
if output.exists() and not prepared.is_file():
    raise SystemExit('DPO destination exists without a prepared config; choose a fresh output.')
if prepared.exists():
    record = json.loads(prepared.read_text())
    expected = dict(updates=1250, accumulation_steps=8, checkpoint_every=50, learning_rate=lr,
        student_resolution=256, precision='fp32', strict_numerics=True, max_grad_norm=1.0,
        prompt_sampling='shuffled_epochs')
    if (record.get('schema_version') != 2 or Path(record['source_run']).resolve() != source
            or record.get('preference_source') != 'pickscore' or record['beta'] != beta
            or any(record['config'].get(key) != value for key, value in expected.items())):
        raise SystemExit('Existing DPO settings differ; restore settings or choose a fresh output.')
if sys.argv[5] == 'train':
    if not prepared.is_file() or not (output / 'latest-checkpoint.txt').is_file():
        raise SystemExit('Finish the 20-update DPO benchmark before submitting full training.')
    latest = Path((output / 'latest-checkpoint.txt').read_text().strip())
    receipt = json.loads((latest / 'dpo-checkpoint.json').read_text())
    if receipt['step'] < 20 or not (latest / 'training-state.pt').is_file():
        raise SystemExit('A resumable checkpoint at update 20 or later is required.')
print('DPO: PickScore labels; 10,000 pairs; 256px; 8 pairs/update; 1,250 updates; beta=' + str(beta))
PY
mkdir -p logs
pick_time="${PICK_DPO_WALLTIME:-24:00:00}"
[[ "$pick_action" != benchmark ]] || pick_time=04:00:00
pick_response=$(sbatch --parsable --account="$PICK_ACCOUNT" --partition="$PICK_PARTITION" \
  --export=ALL --job-name="public10k-dpo-$pick_action" --time="$pick_time" --mem=64G \
  cluster/dpo_public10k.sbatch "$pick_inputs" "$pick_output" "$pick_action" "$pick_beta" "$pick_lr")
pick_id="${pick_response%%;*}"
[[ "$pick_id" =~ ^[0-9]+$ ]] || { printf 'Unexpected sbatch response: %s\n' "$pick_response" >&2; exit 1; }
printf 'DPO %s: %s\nOutput: %s\n' "$pick_action" "$pick_id" "$pick_output"
