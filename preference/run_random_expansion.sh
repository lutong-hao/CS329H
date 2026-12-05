#!/bin/bash
# Invoke only after resource approval, disk mounting, and the throughput smoke test.
set -euo pipefail
: "${EXPANSION_RUN_ROOT:?Set the expansion run directory on the approved data disk}"
: "${EXPANSION_DEADLINE:?Set the fixed Unix deadline for this session}"
: "${EXPANSION_APPROVAL_FILE:?Provide the reviewed launch configuration}"
root=/opt/siglip-attention
run="$EXPANSION_RUN_ROOT"
python="$root/env/bin/python"
code="$root/expand-360k-v1/code"
"$python" - "$EXPANSION_APPROVAL_FILE" "$EXPANSION_DEADLINE" <<'PY'
import json,sys,time
x=json.load(open(sys.argv[1]))
assert x['resources_approved'] and x['throughput_smoke_passed']
assert 0<float(sys.argv[2])-time.time()<=8*3600
assert x['maximum_session_usd']<=40
PY
mkdir -p "$run"
exec 9>"$run/session.lock"
flock -n 9 || exit 1
finish() { code=$?; echo "$code" > "$run/exit-code"; sync; shutdown -h +2; }
trap finish EXIT
remaining=$(python3 - "$EXPANSION_DEADLINE" <<'PY'
import sys,time,math
print(max(1,math.ceil((float(sys.argv[1])-time.time())/60)))
PY
)
shutdown -h +"$remaining"
# Each stage is resumable and cannot run beyond the session deadline.
seconds_left() { python3 - "$EXPANSION_DEADLINE" <<'PY'
import sys,time
print(max(1,int(float(sys.argv[1])-time.time()-120)))
PY
}
timeout --signal=TERM --kill-after=30s "$(seconds_left)" "$python" "$code/materialize_random_expansion.py" \
 --parent "$root/large-attention-v1/data" --plan "$root/expand-360k-v1/plan" --out "$run/data" --workers 12
timeout --signal=TERM --kill-after=30s "$(seconds_left)" "$python" "$code/extract_random_expansion.py" \
 --root "$root" --data "$run/data" --out "$run/cache" --workers 10 --threads 8 --deadline "$EXPANSION_DEADLINE"
touch "$run/complete"
