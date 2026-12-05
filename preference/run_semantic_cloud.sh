#!/usr/bin/env bash
# Shared-space PickScore control on the existing reward-model VM.
# Does not resume training, install dependencies, or manage VM power state.
set -euo pipefail
root="${1:-/opt/siglip-attention}"
output_parent="${2:-$HOME}"
source_dir="$(cd "$(dirname "$0")" && pwd)"
python="$root/env/bin/python"
model="$root/pretrained-geometry/models/pickscore"
anchors="$root/pretrained-geometry/anchors-1024/pickscore-normalized/anchors.jsonl"
test -x "$python"
test -d "$model"
test -s "$anchors"
command -v timeout >/dev/null
"$python" -c 'import numpy, torch, transformers; print("Environment:", numpy.__version__, torch.__version__, transformers.__version__)'
run="$(mktemp -d "$output_parent/semantic-pilot-XXXXXXXX")"
cp "$source_dir/semantic_geometry.py" "$source_dir/semantic_concepts.json" "$run/"
sha256sum "$run/semantic_geometry.py" "$run/semantic_concepts.json" > "$run/source-sha256.txt"
printf 'Run directory: %s\n' "$run"
printf 'This is the prompt-only PickScore control, not trained attention-head interpretation.\n'
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
set +e
timeout --signal=TERM --kill-after=30s 30m "$python" -u "$run/semantic_geometry.py" pickscore-control \
    --model "$model" --bank "$run/semantic_concepts.json" \
    --anchors "$anchors" --output "$run/control" > "$run/run.log" 2>&1
status=$?
set -e
printf '%s\n' "$status" > "$run/exit-code"
cat "$run/run.log"
if [[ "$status" -eq 0 ]]; then
    test -s "$run/control/report.json"
    printf 'Completed report: %s/control/report.json\n' "$run"
else
    printf 'Pilot failed or reached its 30-minute process limit (exit %s). See %s/run.log\n' "$status" "$run" >&2
fi
exit "$status"
