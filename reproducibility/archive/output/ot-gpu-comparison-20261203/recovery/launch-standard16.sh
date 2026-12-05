#!/bin/bash
set -euo pipefail
cd /Users/gabrielvisotsky/CS329H/output/ot-gpu-comparison-20261203/recovery
gcloud=/private/tmp/cs329h-gcloud
project=project-d7740101-852d-4c59-87c
vm=cs329h-dpo-diag-20261203
zone=europe-west4-b
"$gcloud" compute instances create "$vm" --project="$project" --zone="$zone" \
  --machine-type=g2-standard-16 \
  --image=pytorch-2-9-cu129-ubuntu-2204-nvidia-580-v20261125 --image-project=deeplearning-platform-release \
  --boot-disk-size=150GB --boot-disk-type=pd-balanced --boot-disk-auto-delete \
  --provisioning-model=STANDARD --maintenance-policy=TERMINATE --no-restart-on-failure \
  --max-run-duration=3h --instance-termination-action=DELETE --no-service-account --no-scopes \
  --tags="$vm" --labels=purpose=pickscore-diagnostics,budget-usd=25,disposable=true \
  --metadata-from-file=startup-script=bootstrap.sh --format=json --quiet > instance-europe.json
