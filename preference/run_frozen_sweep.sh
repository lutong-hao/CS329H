#!/bin/bash
set -euo pipefail
root=/opt/siglip-attention
run="$root/transformer-10m-sweep-v1"
finish() {
  code=$?
  echo "$code" > "$run/exit-code"
  echo "FOUR_EPOCH_SWEEP_EXIT $code $(date -u)"
  sync
  shutdown -h +15
}
trap finish EXIT
test -f "$run/smoke-passed.json"
test ! -f "$run/finished"
remaining=$(python3 - "$run/deadline" <<'PY'
from pathlib import Path
import math,sys,time
deadline=float(Path(sys.argv[1]).read_text())
uptime=float(Path('/proc/uptime').read_text().split()[0])
assert time.time()+600<deadline<=time.time()+12*3600
assert deadline<time.time()-uptime+24*3600-600
print(math.ceil((deadline-time.time())/60))
PY
)
shutdown -c || true
shutdown -h +"$remaining"
systemd-run --wait --collect --unit=cs329h-frozen-10m-sweep-workers \
  --uid=gabrielvisotsky --gid=gabrielvisotsky \
  --property=WorkingDirectory="$run/code" \
  --property=ProtectSystem=strict --property=PrivateTmp=yes \
  --property=ReadOnlyPaths="$root" --property=ReadWritePaths="$run" \
  --property=MemoryMax=85% --property=RuntimeMaxSec="$((remaining*60-60))" \
  --property=TimeoutStopSec=180 \
  --property=StandardOutput=append:"$run/supervisor.log" \
  --property=StandardError=append:"$run/supervisor.log" \
  --setenv=OMP_NUM_THREADS=1 --setenv=MKL_NUM_THREADS=1 --setenv=OPENBLAS_NUM_THREADS=1 \
  --setenv=PYTHONDONTWRITEBYTECODE=1 --setenv=PYTHONUNBUFFERED=1 \
  --setenv=PYTHONPATH="$run/vendor" \
  --setenv=WANDB_CACHE_DIR="$run/wandb-cache" \
  --setenv=WANDB_CONFIG_DIR="$run/wandb-config" \
  --setenv=WANDB_DATA_DIR="$run/wandb-data" \
  "$root/env/bin/python" "$run/code/run_frozen_sweep.py" \
  --sweep "$run" --workers 4 --threads 1 --microbatch 8
