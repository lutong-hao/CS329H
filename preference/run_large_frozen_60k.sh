#!/bin/bash
set -euo pipefail
root=/opt/siglip-attention
run="$root/large-frozen-60k-v1"
finish() {
  code=$?
  echo "$code" > "$run/exit-code"
  echo "EXPANDED_FROZEN_EXIT $code $(date -u)"
  sync
  shutdown -h +5
}
trap finish EXIT
test -f "$run/smoke/success"
test -f "$run/storage-approved"
test ! -f "$run/finished"
remaining=$(python3 - "$run/deadline" <<'PY'
from pathlib import Path
import sys,time,math
deadline=float(Path(sys.argv[1]).read_text())
assert time.time()+1800<deadline<=time.time()+24*3600
print(math.ceil((deadline-time.time())/60))
PY
)
shutdown -c || true
shutdown -h +"$remaining"
extract_threads=$(nproc)
train_threads=$((extract_threads/2))
systemd-run --wait --collect --unit=cs329h-large-frozen-60k-training \
  --uid=gabrielvisotsky --gid=gabrielvisotsky \
  --property=WorkingDirectory="$run/code" \
  --property=ProtectSystem=strict --property=PrivateTmp=yes \
  --property=ReadOnlyPaths="$root" --property=ReadWritePaths="$run" \
  --property=MemoryMax=80% --property=RuntimeMaxSec="$((remaining*60))" \
  --property=StandardOutput=append:"$run/train.log" \
  --property=StandardError=append:"$run/train.log" \
  --setenv=OMP_NUM_THREADS=4 --setenv=MKL_NUM_THREADS=4 --setenv=OPENBLAS_NUM_THREADS=1 \
  --setenv=PYTHONDONTWRITEBYTECODE=1 --setenv=PYTHONUNBUFFERED=1 \
  "$root/env/bin/python" "$run/code/train_large_frozen.py" \
  --train-threads "$train_threads" --extract-threads "$extract_threads" \
  --expanded --init-checkpoint "$run/source-best-step600.pt" \
  --out "$run/results" --deadline "$(cat "$run/deadline")"
if python3 - "$run/results/session-report.json" <<'PY'
import json,sys
sys.exit(0 if json.load(open(sys.argv[1]))['status']=='training_complete' else 1)
PY
then touch "$run/finished"; fi
