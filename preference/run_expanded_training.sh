#!/bin/bash
set -euo pipefail
root=/opt/siglip-attention
run=/mnt/pickapic360k/train-360k-v1
code="$run/code-v3-phase"
exec 9>"$run/launcher.lock"
flock -n 9 || exit 1
test -f "$run/smoke-passed.json"
test ! -f "$run/finished"
read -r remaining threads microbatch workers < <("$root/env/bin/python" - "$run" <<'PY'
import json,math,time,sys
from pathlib import Path
p=Path(sys.argv[1]);deadline=float((p/'deadline').read_text());cfg=json.loads((p/'execution-settings.json').read_text())
assert cfg['maximum_compute_usd'] <= 40 and cfg['estimated_maximum_compute_usd'] <= 40
assert time.time()+600 < deadline <= time.time()-float(Path('/proc/uptime').read_text().split()[0])+cfg['native_runtime_hours']*3600-300
print(math.ceil((deadline-time.time())/60), cfg['threads'], cfg['microbatch'], cfg['workers'])
PY
)
finish() {
  result=$?
  echo "$result" > "$run/exit-code"
  sync
  shutdown -h +5
}
trap finish EXIT
shutdown -h +"$remaining"
systemd-run --wait --collect --unit=cs329h-train360k-workers \
 --uid=gabrielvisotsky --gid=gabrielvisotsky \
 --property=WorkingDirectory="$code" \
 --property=ProtectSystem=strict --property=PrivateTmp=yes \
 --property=ReadOnlyPaths="$root /mnt/pickapic360k/run" --property=ReadWritePaths="$run" \
 --property=MemoryMax=85% --property=RuntimeMaxSec="$((remaining*60-60))" \
 --property=TimeoutStopSec=240 \
 --property=StandardOutput=append:"$run/supervisor.log" --property=StandardError=append:"$run/supervisor.log" \
 --setenv=OMP_NUM_THREADS="$threads" --setenv=MKL_NUM_THREADS="$threads" --setenv=OPENBLAS_NUM_THREADS=1 \
 --setenv=PYTHONDONTWRITEBYTECODE=1 --setenv=PYTHONUNBUFFERED=1 \
 --setenv=PYTHONPATH="$root/transformer-10m-sweep-v1/vendor" \
 --setenv=WANDB_CACHE_DIR="$run/wandb-cache" --setenv=WANDB_CONFIG_DIR="$run/wandb-config" \
 --setenv=WANDB_DATA_DIR="$run/wandb-data" \
 "$root/env/bin/python" "$code/run_frozen_sweep.py" --sweep "$run" --workers "$workers" \
 --threads "$threads" --microbatch "$microbatch"
