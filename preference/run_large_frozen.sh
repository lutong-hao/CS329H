#!/bin/bash
set -euo pipefail
root=/opt/siglip-attention
run="$root/large-frozen-v1"
finish() {
  code=$?
  echo "$code" > "$run/exit-code"
  echo "LARGE_FROZEN_EXIT $code $(date -u)"
  systemctl disable cs329h-large-frozen-run.service || true
  sync
  shutdown -h +5
}
trap finish EXIT
test -f "$run/smoke/success"
test ! -f "$run/finished"
python3 - "$run/deadline" <<'PY'
from pathlib import Path
import sys,time
p=Path(sys.argv[1])
if not p.exists():p.write_text(str(time.time()+8*3600))
assert float(p.read_text())>time.time()+1800, 'Explicit new bounded deadline needed to resume'
PY
chown gabrielvisotsky:gabrielvisotsky "$run/deadline"
remaining=$(python3 - "$run/deadline" <<'PY'
from pathlib import Path
import sys,time,math
print(max(1,math.ceil((float(Path(sys.argv[1]).read_text())-time.time())/60)))
PY
)
shutdown -c || true
shutdown -h +"$remaining"
systemd-run --wait --collect --unit=cs329h-large-frozen-training \
  --uid=gabrielvisotsky --gid=gabrielvisotsky \
  --property=WorkingDirectory="$run/code" \
  --property=ProtectSystem=strict --property=PrivateTmp=yes \
  --property=ReadOnlyPaths="$root" --property=ReadWritePaths="$run" \
  --property=MemoryMax=12G --property=RuntimeMaxSec=28700 \
  --property=StandardOutput=append:"$run/train.log" \
  --property=StandardError=append:"$run/train.log" \
  --setenv=OMP_NUM_THREADS=2 --setenv=MKL_NUM_THREADS=2 --setenv=OPENBLAS_NUM_THREADS=1 \
  --setenv=PYTHONDONTWRITEBYTECODE=1 --setenv=PYTHONUNBUFFERED=1 \
  "$root/env/bin/python" "$run/code/train_large_frozen.py" \
  --out "$run/results" --deadline "$(cat "$run/deadline")"
touch "$run/finished"
