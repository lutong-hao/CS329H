#!/bin/bash
set -euo pipefail
cd /home/gabrielvisotsky/pickapic-val500-20261205
shard=/home/gabrielvisotsky/pickapic-v2-validation-20261204/validation_unique.parquet
p=/opt/siglip-attention/env/bin/python
pick=$(pgrep -f '^/opt/siglip-attention/env/bin/python -u score_pickscore.py ' || true)
rae=$(pgrep -f '^/opt/siglip-attention/env/bin/python -u score_rae.py ' || true)
if [[ -n "$pick" ]]; then
    kill -STOP "$pick"
    completed=$(wc -l <pickscore-predictions.tmp)
    head -n "$((completed / 16 * 16))" pickscore-predictions.tmp >pickscore-fp32-prefix.jsonl
    printf '%s\n' "$pick" >pickscore-paused.pid
    ( nohup bash -c '"$1" -u score_pickscore_fast.py "$2" >pickscore-fast.log 2>&1; echo "$?" >pickscore-fast.exit' _ "$p" "$shard" & ) </dev/null >/dev/null 2>&1
fi
if [[ -n "$rae" ]]; then
    kill -STOP "$rae"
    printf '%s\n' "$rae" >rae-paused.pid
    ( nohup bash -c 'bash run_rae.sh "$1" score_rae_fast.py >rae-fast.log 2>&1; echo "$?" >rae-fast.exit' _ "$shard" & ) </dev/null >/dev/null 2>&1
fi
