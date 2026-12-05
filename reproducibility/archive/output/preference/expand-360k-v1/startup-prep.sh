#!/bin/bash
set -euo pipefail
run=/opt/siglip-attention/expand-360k-v1
exec > >(tee -a "$run/startup-prep.log" /dev/ttyS0) 2>&1
shutdown -h +175
mountpoint -q /mnt/pickapic360k
install -d -o gabrielvisotsky -g gabrielvisotsky /mnt/pickapic360k/run
cat > "$run/code/run_prep_session.sh" <<'JOB'
#!/bin/bash
set -euo pipefail
run=/opt/siglip-attention/expand-360k-v1
code="$run/code"
python=/opt/siglip-attention/env/bin/python
finish() { result=$?; echo "$result" > "$run/prep-exit-code"; sync; shutdown -h +2; }
trap finish EXIT
exec 9>"$run/session.lock"
flock -n 9 || exit 1
runuser -u gabrielvisotsky -- "$python" "$code/plan_random_expansion.py" --parent /opt/siglip-attention/large-attention-v1/data/manifest.jsonl --out "$run/plan" --workers 8
runuser -u gabrielvisotsky -- "$python" "$code/materialize_random_expansion.py" --parent /opt/siglip-attention/large-attention-v1/data --plan "$run/plan" --out /mnt/pickapic360k/run/data --workers 12
touch "$run/prep-complete"
JOB
systemd-run --unit=cs329h-expand360k-prep --collect --property=RuntimeMaxSec=10380 \
 --property=StandardOutput=append:"$run/prep.log" --property=StandardError=append:"$run/prep.log" \
 --setenv=PYTHONDONTWRITEBYTECODE=1 --setenv=HF_HUB_DOWNLOAD_TIMEOUT=60 \
 /bin/bash "$run/code/run_prep_session.sh"
