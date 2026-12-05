#!/bin/bash
set -euo pipefail
cd /Users/gabrielvisotsky/CS329H/output/ot-gpu-comparison-20261203/recovery
gcloud=/private/tmp/cs329h-gcloud
vm=cs329h-dpo-diag-20261203
location=(--project=project-d7740101-852d-4c59-87c --zone=us-central1-c)
connection=("${location[@]}" --tunnel-through-iap --ssh-key-file=/private/tmp/cs329h-diagnostic-key --quiet)
ready=false
for attempt in $(seq 1 50); do
  status=$("$gcloud" compute instances describe "$vm" "${location[@]}" --format='value(status)' 2>/dev/null || true)
  if test "$status" = RUNNING; then ready=true; break; fi
  if test "$status" = TERMINATED; then echo 'VM terminated before startup'; exit 1; fi
  sleep 30
done
if ! "$ready"; then echo 'VM did not start within monitor window'; exit 1; fi
"$gcloud" compute instances describe "$vm" "${location[@]}" --format=json > verified-instance.json
python3 - <<'PY'
import json
d=json.load(open('verified-instance.json'));s=d['scheduling']
assert int(s['maxRunDuration']['seconds'])==10800
assert s['instanceTerminationAction']=='DELETE' and not s['automaticRestart']
assert all(disk['autoDelete'] for disk in d['disks'])
assert not d.get('serviceAccounts')
print('VM running; deletion safeguards verified.',flush=True)
PY
ready=false
for attempt in $(seq 1 30); do
  if "$gcloud" compute ssh "$vm" "${connection[@]}" --ssh-key-expire-after=4h \
    --ssh-flag='-o ConnectTimeout=10' --command='test -d /opt/cs329h' > ssh-ready.log 2>&1; then ready=true; break; fi
  sleep 10
done
if ! "$ready"; then cat ssh-ready.log; exit 1; fi
"$gcloud" compute scp ../teacher-data.tgz "$vm:cs329h-teacher-data.tgz" "${connection[@]}"
"$gcloud" compute scp ../payload-reviewed.tgz "$vm:cs329h-payload.tgz" "${connection[@]}"
"$gcloud" compute scp recovery-results.tgz "$vm:cs329h-recovery-results.tgz" "${connection[@]}"
"$gcloud" compute scp resume-code.tgz "$vm:cs329h-resume-code.tgz" "${connection[@]}"
"$gcloud" compute ssh "$vm" "${connection[@]}" \
  --command='sudo mv cs329h-recovery-results.tgz /opt/cs329h/recovery-results.tgz && sudo mv cs329h-resume-code.tgz /opt/cs329h/resume-code.tgz && sudo mv cs329h-teacher-data.tgz /opt/cs329h/teacher-data.tgz && sudo mv cs329h-payload.tgz /opt/cs329h/payload.tgz && sudo touch /opt/cs329h/payload.ready'
echo 'Diagnostic payload delivered; GPU bootstrap started.'
