#!/bin/bash
# The exact single-VM network exception must already be approved and applied.
set -euo pipefail
cd /Users/gabrielvisotsky/CS329H/output/gpu-diagnostics-20261203
gcloud=/private/tmp/cs329h-gcloud
project=project-d7740101-852d-4c59-87c
vm=cs329h-dpo-diag-20261203
zone=europe-west4-b
"$gcloud" compute firewall-rules create "$vm-iap" --project="$project" --network=default --direction=INGRESS --priority=800 --allow=tcp:22 --source-ranges=35.235.240.0/20 --target-tags="$vm" --quiet
"$gcloud" compute firewall-rules create "$vm-deny" --project="$project" --network=default --direction=INGRESS --priority=900 --action=DENY --rules=all --source-ranges=0.0.0.0/0 --target-tags="$vm" --quiet
"$gcloud" compute instances create "$vm" --project="$project" --zone="$zone" \
  --machine-type=g2-standard-8 \
  --image=pytorch-2-9-cu129-ubuntu-2204-nvidia-580-v20261125 --image-project=deeplearning-platform-release \
  --boot-disk-size=150GB --boot-disk-type=pd-balanced --boot-disk-auto-delete \
  --provisioning-model=STANDARD --maintenance-policy=TERMINATE --no-restart-on-failure \
  --max-run-duration=3h --instance-termination-action=DELETE --no-service-account --no-scopes \
  --tags="$vm" --labels=purpose=pickscore-diagnostics,budget-usd=25,disposable=true \
  --metadata-from-file=startup-script=bootstrap.sh --format=json --quiet > instance.json
"$gcloud" compute instances describe "$vm" --project="$project" --zone="$zone" --format=json > verified-instance.json
python3 - <<'PY'
import json
d=json.load(open('verified-instance.json'));s=d['scheduling']
assert int(s['maxRunDuration']['seconds'])==10800
assert s['instanceTerminationAction']=='DELETE' and not s['automaticRestart']
assert s['provisioningModel']=='STANDARD'
assert all(disk['autoDelete'] for disk in d['disks'])
assert not d.get('serviceAccounts')
print('Verified automatic deletion and no service-account credentials.')
PY
