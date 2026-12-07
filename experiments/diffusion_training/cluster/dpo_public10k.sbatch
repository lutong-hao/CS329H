#!/usr/bin/env bash
# Usage: sbatch cluster/dpo_public10k.sbatch SOURCE OUTPUT benchmark|train BETA LR
#SBATCH --job-name=public10k-dpo
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --gres=gpu:1
#SBATCH --time=24:00:00
#SBATCH --output=logs/%x-%j.out
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the cloned repository}"
source cluster/env.sh
cd "$PICK_REPO_ROOT"
if [[ $# != 5 || ( "$3" != benchmark && "$3" != train ) ]]; then
  printf 'Expected SOURCE OUTPUT benchmark|train BETA LR.\n' >&2
  exit 2
fi
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONUNBUFFERED=1
"$PICK_VENV/bin/python" -u -m distillation.dpo prepare \
  --source "$1" --output "$2" --updates 1250 --beta "$4" --learning-rate "$5" \
  --accumulation-steps 8 --checkpoint-every 50 --preference-source pickscore --resume
"$PICK_VENV/bin/python" - "$2" <<'PY'
import json, sys
from pathlib import Path
record = json.loads((Path(sys.argv[1]) / 'dpo-config.json').read_text())
if (record['train_pairs'], record['heldout_pairs'], record['eligible_pairs']) != (10000, 500, 10000):
    raise SystemExit('Exact pair exposure requires 10,000 eligible PickScore pairs. Inspect preferences/ties; do not silently change the comparison population.')
PY
pick_cap=()
[[ "$3" != benchmark ]] || pick_cap=(--stop-after-updates 20)
"$PICK_VENV/bin/python" -u -m distillation.dpo train --output "$2" --resume ${pick_cap[@]+"${pick_cap[@]}"}
[[ "$3" != benchmark ]] || exit 0
# A repeated full-run submission reuses only a completed, verified evaluation.
# Preserve partial evaluation artifacts before retrying the shared evaluation.
"$PICK_VENV/bin/python" - "$1" "$2" <<'PY'
import json, sys, time
from pathlib import Path
from types import SimpleNamespace
from distillation.dpo import write_json
from distillation.matched_evaluation import run, validate_inputs
source, root = map(Path, sys.argv[1:])
checkpoint = Path((root / 'latest-checkpoint.txt').read_text().strip())
destination = root / 'matched-evaluation'
complete = False
if destination.exists():
    status_path = destination / 'status.json'
    status = json.loads(status_path.read_text()) if status_path.exists() else {}
    if status.get('status') == 'complete':
        _, _, expected = validate_inputs(source, checkpoint)
        actual = json.loads((destination / 'evaluation-contract.json').read_text())
        if actual != expected or not (destination / 'evaluation-report.json').is_file():
            raise ValueError('Existing DPO evaluation does not match the current adapter/inputs.')
        complete = True
    else:
        destination.rename(root / f'matched-evaluation-interrupted-{time.time_ns()}')
if not complete:
    run(SimpleNamespace(source=source, adapter=checkpoint, output=destination))
status = json.loads((root / 'status.json').read_text())
status.update(status='complete', stage='matched-evaluation', evaluation='matched-evaluation/evaluation-report.json')
write_json(root / 'status.json', status)
PY
