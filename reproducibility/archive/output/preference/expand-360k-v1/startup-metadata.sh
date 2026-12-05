#!/bin/bash
set -euo pipefail
run=/opt/siglip-attention/expand-360k-v1
install -d -o gabrielvisotsky -g gabrielvisotsky "$run" "$run/code"
exec > >(tee -a "$run/startup.log" /dev/ttyS0) 2>&1
shutdown -h +115
if [[ -e "$run/plan/report.json" ]]; then exit 0; fi
# The previous training sweep is complete. This service only indexes public metadata.
systemd-run --unit=cs329h-expand-metadata --collect --uid=gabrielvisotsky --gid=gabrielvisotsky \
 --property=MemoryMax=8G --property=CPUQuota=200% --property=RuntimeMaxSec=6600 \
 --property=StandardOutput=append:"$run/metadata.log" --property=StandardError=append:"$run/metadata.log" \
 --setenv=HF_HUB_ETAG_TIMEOUT=30 --setenv=HF_HUB_DOWNLOAD_TIMEOUT=60 --setenv=PYTHONDONTWRITEBYTECODE=1 \
 /bin/bash -c 'set -e; p=/opt/siglip-attention/env/bin/python; c=/opt/siglip-attention/expand-360k-v1/code/plan_random_expansion.py; parent=/opt/siglip-attention/large-attention-v1/data/manifest.jsonl; out=/opt/siglip-attention/expand-360k-v1; "$p" "$c" --parent "$parent" --out "$out/smoke-plan" --workers 4 --limit-shards 4; "$p" "$c" --parent "$parent" --out "$out/plan" --workers 8'
