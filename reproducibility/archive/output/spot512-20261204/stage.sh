#!/bin/bash
set -euo pipefail
cd /Users/gabrielvisotsky/CS329H/output/spot512-20261204
gc=(sh "$PWD/gcloud.sh")
vm=cs329h-dpo-diag-20261203
opts=(--project=project-d7740101-852d-4c59-87c --zone=us-central1-c --tunnel-through-iap --ssh-key-file=/private/tmp/spot512-key --quiet)
if ! test -f /private/tmp/spot512-key; then ssh-keygen -q -t ed25519 -N '' -C spot512-20261204 -f /private/tmp/spot512-key; fi
ready=false
for i in $(seq 1 20); do
  if "${gc[@]}" compute ssh "$vm" "${opts[@]}" --ssh-key-expire-after=10h --ssh-flag='-o ConnectTimeout=10' --command='test -d /opt/cs329h' > ssh-ready.log 2>&1; then ready=true; break; fi
  sleep 10
done
if ! "$ready"; then cat ssh-ready.log; exit 1; fi
"${gc[@]}" compute scp ../ot-gpu-comparison-20261203/payload-reviewed.tgz "$vm:spot512-payload.tgz" "${opts[@]}"
"${gc[@]}" compute scp ../ot-gpu-comparison-20261203/teacher-data.tgz "$vm:spot512-teachers.tgz" "${opts[@]}"
"${gc[@]}" compute scp new-code.tgz "$vm:spot512-code.tgz" "${opts[@]}"
"${gc[@]}" compute ssh "$vm" "${opts[@]}" --command='set -e; sudo mv spot512-payload.tgz /opt/cs329h/payload.tgz; sudo mv spot512-teachers.tgz /opt/cs329h/teacher-data.tgz; sudo mv spot512-code.tgz /opt/cs329h/new-code.tgz; sudo touch /opt/cs329h/payload.ready'
