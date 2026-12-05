#!/usr/bin/env bash
# Execute from the repository root in an authenticated gcloud environment.
# Creates ONE disposable VM only after all preflight checks pass.
set -euo pipefail
PROJECT=project-d7740101-852d-4c59-87c
REGION=us-central1
ZONE=us-central1-a
VM=cs329h-distill-check-20261119
STARTUP=output/distillation/gce-check/startup.sh
test -f "$STARTUP" || { echo 'First run: python3 -m distillation.build_gce_startup'; exit 2; }
command -v gcloud >/dev/null
mkdir -p output/distillation/gce-check
gcloud compute project-info describe --project="$PROJECT" --format=json \
  > output/distillation/gce-check/project-preflight.json
gcloud compute regions describe "$REGION" --project="$PROJECT" --format=json \
  > output/distillation/gce-check/region-preflight.json
python3 - <<'PY'
import json
from pathlib import Path
root = Path('output/distillation/gce-check')
required = {'project': {'GPUS_ALL_REGIONS': 1, 'CPUS_ALL_REGIONS': 4},
            'region': {'NVIDIA_L4_GPUS': 1, 'G2_CPUS': 4}}
for scope, metrics in required.items():
    data = json.loads((root / f'{scope}-preflight.json').read_text())
    quotas = {q['metric']: q for q in data['quotas']}
    for metric, amount in metrics.items():
        q = quotas.get(metric)
        # Fail closed for GPU quota, but some CPU quotas are omitted on newer
        # accounts. The create API still enforces all applicable CPU limits.
        if q is None and 'GPU' in metric:
            raise SystemExit(f'Cannot verify {metric}; stop before spending')
        if q is not None and q['limit'] - q.get('usage', 0) < amount:
            raise SystemExit(f'Insufficient {metric}: {q}; need {amount} additional')
print('Quota preflight passed. One-hour compute+disk+IP estimate: about $0.73, excluding tax.')
print('Budget: $2 total incremental spend; do not launch replacement attempts without accounting for prior spend.')
PY
# Resolve a current official PyTorch image before the paid VM exists.
gcloud compute images describe-from-family pytorch-latest-gpu \
  --project=deeplearning-platform-release --format=json \
  > output/distillation/gce-check/image.json
IMAGE=$(python3 -c "import json; print(json.load(open('output/distillation/gce-check/image.json'))['selfLink'])")
gcloud compute instances create "$VM" \
  --project="$PROJECT" --zone="$ZONE" --machine-type=g2-standard-4 \
  --image="$IMAGE" --boot-disk-size=100GB --boot-disk-type=pd-balanced \
  --boot-disk-auto-delete --provisioning-model=STANDARD \
  --maintenance-policy=TERMINATE --no-restart-on-failure \
  --max-run-duration=1h --instance-termination-action=DELETE \
  --no-service-account --no-scopes \
  --metadata-from-file="startup-script=$STARTUP" \
  --labels=purpose=distillation-smoke,budget-usd=2,disposable=true \
  --format=json > output/distillation/gce-check/instance.json
gcloud compute instances describe "$VM" --project="$PROJECT" --zone="$ZONE" \
  --format='json(name,status,machineType,scheduling,disks,networkInterfaces)' \
  > output/distillation/gce-check/verified-instance.json
python3 - <<'PY'
import json
p='output/distillation/gce-check/verified-instance.json'
d=json.load(open(p));s=d['scheduling']
assert int(s['maxRunDuration']['seconds']) == 3600
assert s['instanceTerminationAction'] == 'DELETE'
assert all(x['autoDelete'] for x in d['disks'])
print('Verified one-hour automatic VM deletion and boot-disk auto-delete.')
PY
