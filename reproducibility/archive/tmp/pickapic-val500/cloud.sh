#!/bin/bash
set -euo pipefail
export CLOUDSDK_PYTHON=/Users/gabrielvisotsky/.cache/codex-runtimes/codex-primary-runtime/dependencies/python/bin/python3
cloud=tmp/rae-cloud-test/google-cloud-sdk/bin/gcloud
flags=(--project=project-d7740101-852d-4c59-87c --zone=us-east1-d --quiet)
target=gabrielvisotsky@cs329h-siglip-attention-d
remote=/home/gabrielvisotsky/pickapic-val500-20261205
stage=tmp/pickapic-val500
out=output/preference/pickapic-validation-all500
hpd=output/preference/hpdv3-unseen-additional
ssh_vm() { "$cloud" compute ssh "$target" "${flags[@]}" --ssh-flag='-o ConnectTimeout=8' --command "$1"; }
scp_vm() { "$cloud" compute scp "$@" "${flags[@]}"; }
case "$1" in
launch)
    ssh_vm "mkdir -p $remote"
    scp_vm "$stage/score_pickscore.py" "$stage/hpd-image-checksums.txt" "$target:$remote/"
    shard=$(ssh_vm "find /home/gabrielvisotsky /opt/siglip-attention -xdev -type f -name '*validation_unique*.parquet' -size +100M -print -quit 2>/dev/null || true")
    if [[ -z "$shard" ]]; then
        scp_vm "$stage/shard.parquet" "$target:$remote/"
        shard="$remote/shard.parquet"
    fi
    ssh_vm "cd $remote && nohup bash -c '/opt/siglip-attention/env/bin/python -u score_pickscore.py \"$shard\" >pickscore.log 2>&1; echo \$? >pickscore.exit' </dev/null >/dev/null 2>&1 &"
    echo 'PickScore scoring started'
    ;;
images)
    ssh_vm "cd /opt/siglip-attention/hpdv3-geometry && sha256sum --quiet -c $remote/hpd-image-checksums.txt && cut -c 67- $remote/hpd-image-checksums.txt | tar -cf $remote/hpd-images.tar -T -"
    scp_vm "$target:$remote/hpd-images.tar" "$stage/hpd-images.tar"
    python3 - "$stage" "$hpd" <<'PY'
import hashlib, json, pathlib, sys, tarfile
stage, hp = map(pathlib.Path, sys.argv[1:])
checksum = {path: digest for digest,path in (line.split() for line in (stage/'hpd-image-checksums.txt').read_text().splitlines())}
archive = stage/'hpd-images.tar'
with tarfile.open(archive) as tar:
    entries = tar.getmembers()
    assert len(entries) == len(checksum) and set(checksum) == {entry.name for entry in entries}
    for entry in entries:
        assert entry.isfile() and hashlib.sha256(tar.extractfile(entry).read()).hexdigest() == checksum[entry.name]
metadata = dict(images=len(checksum), pairs=len(checksum)//2, sha256=hashlib.sha256(archive.read_bytes()).hexdigest(), archive='images.tar')
archive.replace(hp/'images.tar')
(hp/'image-archive.json').write_text(json.dumps(metadata,indent=2)+'\n')
print('Verified and saved', len(checksum), 'additional HPDv3 images')
PY
    ;;
rae)
    scp_vm "$stage/score_rae.py" "$stage/run_rae.sh" "$stage/rae-inputs.tar" "$target:$remote/"
    shard=$(ssh_vm "find /home/gabrielvisotsky /opt/siglip-attention -xdev -type f -name '*validation_unique*.parquet' -size +100M -print -quit 2>/dev/null || true")
    if [[ -z "$shard" ]]; then shard="$remote/shard.parquet"; fi
    ssh_vm "( cd $remote || exit 1; rm -f rae.exit; nohup bash -c 'bash run_rae.sh \"$shard\" >rae.log 2>&1; echo \$? >rae.exit' & ) </dev/null >/dev/null 2>&1"
    ;;
fast)
    scp_vm "$stage/score_pickscore_fast.py" "$stage/score_rae_fast.py" "$stage/start_fast.sh" "$stage/run_rae.sh" "$target:$remote/"
    ssh_vm "cd $remote && bash start_fast.sh"
    ;;
status)
    ssh_vm "cd $remote && for group in pickscore rae pickscore-fast rae-fast; do if test -f \"\$group.log\"; then echo \"\$group\"; cat \"\$group.exit\" 2>/dev/null || true; tail -n 6 \"\$group.log\"; fi; done"
    ;;
rae-collect)
    ssh_vm "cd $remote/$out && test \"\$(wc -l <rae-predictions.jsonl)\" = 500 && test -s rae-provenance.json"
    scp_vm "$target:$remote/$out/rae-predictions.jsonl" "$target:$remote/$out/rae-provenance.json" "$out/"
    ;;
summarize|preflight)
    mkdir -p "$stage/replay"
    cp output/preference/pickapic-v2-validation/report.json "$stage/replay/archived-cloud-report.json"
    cp output/preference/pickapic-v2-validation/frozen-predictions.jsonl "$stage/replay/archived-frozen-predictions.jsonl"
    cp output/preference/pickapic-v2-validation/lora-predictions.jsonl "$stage/replay/archived-lora-predictions.jsonl"
    scp_vm "$stage/summarize.py" "$stage/replay/archived-cloud-report.json" "$stage/replay/archived-frozen-predictions.jsonl" "$stage/replay/archived-lora-predictions.jsonl" "$target:$remote/"
    shard=$(ssh_vm "find /home/gabrielvisotsky /opt/siglip-attention -xdev -type f -name '*validation_unique*.parquet' -size +100M -print -quit 2>/dev/null || true")
    if [[ -z "$shard" ]]; then shard="$remote/shard.parquet"; fi
    if [[ "$1" = preflight ]]; then
        ssh_vm "cd $remote && /opt/siglip-attention/env/bin/python summarize.py \"$shard\" --preflight"
        exit
    fi
    ssh_vm "cd $remote && ( test \"\$(cat pickscore-fast.exit 2>/dev/null)\" = 0 || test \"\$(cat pickscore.exit 2>/dev/null)\" = 0 ) && test -s $out/rae-provenance.json && test \"\$(wc -l <$out/rae-predictions.jsonl)\" = 500 && /opt/siglip-attention/env/bin/python summarize.py \"$shard\""
    scp_vm "$target:$remote/report.json" "$target:$remote/pickscore-predictions.jsonl" "$target:$remote/pickscore-provenance.json" "$out/"
    scp_vm "$target:$remote/$out/rae-predictions.jsonl" "$target:$remote/$out/rae-provenance.json" "$out/"
    ;;
collect)
    ssh_vm "cd $remote && test \"\$(cat pickscore.exit)\" = 0"
    scp_vm "$target:$remote/pickscore-predictions.jsonl" "$target:$remote/pickscore-provenance.json" "$out/"
    ;;
esac
