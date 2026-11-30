#!/usr/bin/env bash
# Run immediately after launching the disposable pilot, in Cloud Shell.
# Saves results in Cloud Shell's persistent home, then deletes this VM early.
# Policy restoration remains a separate step using the saved original policy.
set -euo pipefail
project=${1:?project}; zone=${2:?zone}; vm=${3:?pilot VM}; destination=${4:?fresh destination}
test "$vm" = cs329h-pickscore-pilot-20261129 || { echo 'Refusing an unrecognized VM'; exit 2; }
mkdir "$destination"
started=$SECONDS
collected=false
while (( SECONDS - started < 9900 )); do
  gcloud compute instances get-serial-port-output "$vm" --project="$project" --zone="$zone" \
    > "$destination/serial.log" 2> "$destination/serial-error.log" || true
  if timeout 45s gcloud compute ssh "$vm" --project="$project" --zone="$zone" --tunnel-through-iap --quiet \
      --command='test -f /opt/pickscore-pilot/DONE' > "$destination/poll.log" 2>&1; then
    if timeout 8m gcloud compute scp "$vm:/opt/pickscore-pilot/results.tgz" "$destination/results.tgz" \
        --project="$project" --zone="$zone" --tunnel-through-iap --quiet; then
      tar -tzf "$destination/results.tgz" > "$destination/archive-contents.txt"
      sha256sum "$destination/results.tgz" > "$destination/results.sha256"
      collected=true
      break
    fi
  fi
  sleep 60
done
# Never delete other resources. The independent GCE expiry remains the fallback.
gcloud compute instances delete "$vm" --project="$project" --zone="$zone" --quiet
gcloud compute firewall-rules delete "$vm-iap" "$vm-deny" --project="$project" --quiet
echo "Collected results: $collected. Restore the saved external-IP policy now."
"$collected"
