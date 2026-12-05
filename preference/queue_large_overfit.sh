#!/bin/bash
set -euo pipefail
root=/opt/siglip-attention
run="$root/large-overfit-20261119"
finish() {
  code=$?
  echo "$code" > "$run/queue-exit-code"
  sync
  shutdown -h +5
}
trap finish EXIT
echo "WAITING_FOR_EXISTING_EVALUATION $(date -u)"
while systemctl is-active --quiet cs329h-large-lora-training.service || systemctl is-active --quiet cs329h-large-lora-queue.service; do
  sleep 10
done
# The previous queue schedules shutdown on completion; replace it with this
# diagnostic's bounded stop only once that queue has fully exited.
remaining=$(python3 - "$run/deadline" <<'PY'
import math,sys,time
from pathlib import Path
d=float(Path(sys.argv[1]).read_text())-time.time()
assert d>600, 'Insufficient diagnostic time; leave VM stopped'
print(math.ceil(d/60))
PY
)
shutdown -c || true
shutdown -h +"$remaining"
test -f "$run/smoke/report.json"
python3 - "$run/smoke/report.json" <<'PY'
import json,sys
d=json.load(open(sys.argv[1]))
assert d['complete'] and all(a['steps']==1 for a in d['arms'].values())
PY
echo "STARTING_OVERFIT_DIAGNOSTIC $(date -u)"
systemd-run --wait --collect --unit=cs329h-large-overfit \
  --uid=gabrielvisotsky --gid=gabrielvisotsky \
  --property=WorkingDirectory="$run/code" \
  --property=ProtectSystem=strict --property=PrivateTmp=yes \
  --property=ReadOnlyPaths="$root" --property=ReadWritePaths="$run" \
  --property=Nice=10 --property=MemoryMax=12G \
  --property=RuntimeMaxSec="$((remaining*60))" \
  --property=StandardOutput=append:"$run/run.log" \
  --property=StandardError=append:"$run/run.log" \
  --setenv=OMP_NUM_THREADS=2 --setenv=MKL_NUM_THREADS=2 \
  --setenv=OPENBLAS_NUM_THREADS=1 --setenv=TOKENIZERS_PARALLELISM=false \
  --setenv=PYTHONDONTWRITEBYTECODE=1 --setenv=PYTHONUNBUFFERED=1 \
  "$root/env/bin/python" "$run/code/diagnose_large_overfit.py" \
  --out "$run/results" --deadline "$(cat "$run/deadline")"
touch "$run/finished"
