#!/bin/bash
set -euo pipefail
cd /Users/gabrielvisotsky/CS329H/output/gpu-diagnostics-20261203
for attempt in $(seq 1 16); do
  if /private/tmp/cs329h-gcloud compute instances create cs329h-dpo-diag-20261203 \
    --project=project-d7740101-852d-4c59-87c --zone=us-west4-a --machine-type=g2-standard-8 \
    --image=pytorch-2-9-cu129-ubuntu-2204-nvidia-580-v20261125 --image-project=deeplearning-platform-release \
    --boot-disk-size=150GB --boot-disk-type=pd-balanced --boot-disk-auto-delete \
    --provisioning-model=SPOT --maintenance-policy=TERMINATE --no-restart-on-failure \
    --max-run-duration=3h --instance-termination-action=DELETE --no-service-account --no-scopes \
    --tags=cs329h-dpo-diag-20261203 --labels=purpose=pickscore-diagnostics,budget-usd=25,disposable=true \
    --metadata-from-file=startup-script=bootstrap.sh --format=json --quiet > instance.json 2> create-error.log; then
    echo 'VM created successfully.'
    exit 0
  fi
  cat create-error.log
  if ! /usr/bin/grep -q 'Constraint constraints/compute.vmExternalIpAccess violated' create-error.log; then exit 1; fi
  echo "Policy propagation pending, attempt $attempt/16."
  sleep 40
done
exit 1
