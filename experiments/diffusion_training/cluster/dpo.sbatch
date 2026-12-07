#!/usr/bin/env bash
# Usage: sbatch cluster/dpo.sbatch SOURCE_RUN NEW_OUTPUT [UPDATES] [BETA]
#SBATCH --job-name=pickscore-dpo
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --gres=gpu:1
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x-%j.out
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the cloned repository}"
source cluster/env.sh
cd "$PICK_REPO_ROOT"
if [[ $# -lt 2 || $# -gt 4 ]]; then
  printf 'Usage: sbatch cluster/dpo.sbatch SOURCE_RUN NEW_OUTPUT [UPDATES] [BETA]\n' >&2
  exit 2
fi
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONUNBUFFERED=1
"$PICK_VENV/bin/python" -u -m distillation.dpo prepare \
  --source "$1" --output "$2" --updates "${3:-1000}" \
  --learning-rate 1e-5 --beta "${4:-5000}" --accumulation-steps 1
"$PICK_VENV/bin/python" -u -m distillation.dpo train --output "$2"
checkpoint=$(cat "$2/latest-checkpoint.txt")
"$PICK_VENV/bin/python" -u -m distillation.matched_evaluation \
  --source "$1" --adapter "$checkpoint" --output "$2/matched-evaluation"
"$PICK_VENV/bin/python" - "$2" <<'PY'
import json
from pathlib import Path
import sys
from distillation.dpo import write_json
root = Path(sys.argv[1])
status = json.loads((root / 'status.json').read_text())
status.update(status='complete', stage='matched-evaluation', evaluation='matched-evaluation/evaluation-report.json')
write_json(root / 'status.json', status)
PY
