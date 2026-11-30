#!/usr/bin/env bash
# Run in authenticated Cloud Shell after data preparation and network approval.
# Usage: bash distillation/gce_pilot_launch.sh PROJECT ZONE VM IMAGE PAYLOAD [MACHINE]
set -euo pipefail
project=${1:?project}; zone=${2:?zone}; vm=${3:?new VM name}; image=${4:?pinned official image}; payload=${5:?startup payload}
machine=${6:-g2-standard-4}
accelerator_args=()
case "$machine" in
  g2-standard-4) ;;
  n1-standard-4) accelerator_args=(--accelerator=type=nvidia-tesla-t4,count=1) ;;
  *) echo 'Unsupported benchmark machine'; exit 2;;
esac
test -s "$payload"
case "$zone" in us-central1-a|us-central1-b|us-central1-c) ;; *) echo 'This budget was priced for us-central1'; exit 2;; esac
record="output/gce-$vm"
mkdir "$record"
gcloud compute images describe "$image" --project=deeplearning-platform-release --format=json > "$record/image.json"
gcloud compute project-info describe --project="$project" --format=json > "$record/project.json"
gcloud compute regions describe us-central1 --project="$project" --format=json > "$record/region.json"
python3 - "$record" "$machine" <<'PY'
import json, sys
from pathlib import Path
root=Path(sys.argv[1])
regional = {'SSD_TOTAL_GB': 150}
regional.update({'NVIDIA_T4_GPUS': 1, 'CPUS': 4} if sys.argv[2] == 'n1-standard-4' else {'NVIDIA_L4_GPUS': 1})
for scope, required in [('project', {'GPUS_ALL_REGIONS': 1}), ('region', regional)]:
    quotas={q['metric']: q for q in json.loads((root/f'{scope}.json').read_text())['quotas']}
    for metric, amount in required.items():
        q=quotas.get(metric)
        if q is None or q['limit']-q.get('usage', 0)<amount:
            raise SystemExit(f'Insufficient or unverifiable quota: {metric}: {q}')
PY
# These rules restrict only the new pilot tag. They add no public inbound port.
gcloud compute firewall-rules create "$vm-iap" --project="$project" --network=default \
  --direction=INGRESS --priority=800 --allow=tcp:22 --source-ranges=35.235.240.0/20 --target-tags="$vm"
gcloud compute firewall-rules create "$vm-deny" --project="$project" --network=default \
  --direction=INGRESS --priority=900 --action=DENY --rules=all --source-ranges=0.0.0.0/0 --target-tags="$vm"
cat > "$record/bootstrap.sh" <<'SH'
#!/usr/bin/env bash
set -euo pipefail
mkdir -p /opt/pickscore-pilot
# Data/code transfer must finish within 15 minutes; never start twice.
for attempt in $(seq 1 90); do
  if test -f /opt/pickscore-pilot/payload.ready; then
    exec bash /opt/pickscore-pilot/payload.sh
  fi
  sleep 10
done
echo 'Payload did not arrive; no diagnostic started' > /opt/pickscore-pilot/bootstrap-error
SH
# One fixed VM identity; retry only a policy-propagation rejection before creation.
# Never retry capacity/quota errors or replace a running VM.
create_vm() {
gcloud compute instances create "$vm" --project="$project" --zone="$zone" \
  --machine-type="$machine" "${accelerator_args[@]}" --image="$image" --image-project=deeplearning-platform-release \
  --boot-disk-size=150GB --boot-disk-type=pd-balanced --boot-disk-auto-delete \
  --provisioning-model=STANDARD --maintenance-policy=TERMINATE --no-restart-on-failure \
  --max-run-duration=3h --instance-termination-action=DELETE --no-service-account --no-scopes \
  --tags="$vm" --labels=purpose=pickscore-pilot,budget-usd=10,disposable=true \
  --metadata-from-file="startup-script=$record/bootstrap.sh" --format=json > "$record/instance.json" 2> "$record/create-error.log"
}
for attempt in $(seq 1 16); do
  if create_vm; then break; fi
  cat "$record/create-error.log" >&2
  if ! grep -q "Constraint constraints/compute.vmExternalIpAccess violated" "$record/create-error.log" || (( attempt == 16 )); then exit 1; fi
  if gcloud compute instances describe "$vm" --project="$project" --zone="$zone" >/dev/null 2>&1; then exit 1; fi
  echo "Waiting 60 seconds for the approved network policy to propagate (attempt $attempt/16)."
  sleep 60
done
gcloud compute instances describe "$vm" --project="$project" --zone="$zone" \
  --format=json > "$record/verified-instance.json"
python3 - "$record/verified-instance.json" <<'PY'
import json, sys
d=json.load(open(sys.argv[1])); s=d['scheduling']
assert int(s['maxRunDuration']['seconds']) == 10800
assert s['instanceTerminationAction'] == 'DELETE' and not s['automaticRestart']
assert all(x['autoDelete'] for x in d['disks'])
assert not d.get('serviceAccounts')
print('Verified 3-hour deletion, automatic disk deletion, no restart, no cloud credentials.')
PY
ssh_ready=false
for attempt in $(seq 1 24); do
  if gcloud compute ssh "$vm" --project="$project" --zone="$zone" --tunnel-through-iap --quiet \
    --ssh-flag='-o ConnectTimeout=10' --command='test -d /opt/pickscore-pilot' > "$record/ssh-ready.log" 2>&1; then
    ssh_ready=true; break
  fi
  sleep 10
done
if ! "$ssh_ready"; then cat "$record/ssh-ready.log" >&2; exit 1; fi
gcloud compute scp "$payload" "$vm:pickscore-payload.sh" --project="$project" --zone="$zone" --tunnel-through-iap --quiet
gcloud compute ssh "$vm" --project="$project" --zone="$zone" --tunnel-through-iap --quiet \
  --command='sudo mv pickscore-payload.sh /opt/pickscore-pilot/payload.sh && sudo touch /opt/pickscore-pilot/payload.ready'
echo "Started $vm; collect /opt/pickscore-pilot/results.tgz before expiry. Records: $record"
