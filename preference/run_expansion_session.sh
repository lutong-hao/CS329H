#!/bin/bash
set -euo pipefail
root=/opt/siglip-attention
run="$root/expand-360k-v1"
code="$run/code"
python="$root/env/bin/python"
: "${EXPANSION_DEADLINE:?A fixed eight-hour deadline is required}"
mountpoint -q /mnt/pickapic360k
mkdir -p /mnt/pickapic360k/run
chown gabrielvisotsky:gabrielvisotsky /mnt/pickapic360k/run
exec 9>"$run/session.lock"
flock -n 9 || exit 1
finish() { result=$?; echo "$result" > "$run/session-exit-code"; sync; shutdown -h +2; }
trap finish EXIT
run_user() { runuser -u gabrielvisotsky -- "$@"; }
run_user "$python" "$code/plan_random_expansion.py" --parent "$root/large-attention-v1/data/manifest.jsonl" --out "$run/plan" --workers 8 &
plan_pid=$!
bench="/mnt/pickapic360k/run/benchmark-$(date +%s)"
run_user "$python" "$code/benchmark_expansion_parallel.py" --out "$bench"
wait "$plan_pid"
"$python" - "$bench/report.json" "$run/plan/report.json" "$run/approval.json" <<'PY'
import json,sys,time
b=json.load(open(sys.argv[1]));plan=json.load(open(sys.argv[2]))
config=dict(resources_approved=True,throughput_smoke_passed=b['success'],maximum_session_usd=40,
 benchmark=b,provisional_extraction_hours=plan['provisional_new_image_uids']/b['images_per_second']/3600)
open(sys.argv[3],'w').write(json.dumps(config,indent=2))
print('EXPANSION_BENCHMARK',json.dumps(config),flush=True)
PY
export EXPANSION_RUN_ROOT=/mnt/pickapic360k/run
export EXPANSION_APPROVAL_FILE="$run/approval.json"
/bin/bash "$code/run_random_expansion.sh"
