#!/bin/bash
set -euo pipefail
cd /Users/gabrielvisotsky/CS329H/output/ot-gpu-comparison-20261203
mkdir -p collected
common=(--project=project-d7740101-852d-4c59-87c --zone=us-central1-c --tunnel-through-iap --ssh-key-file=/private/tmp/cs329h-diagnostic-key --quiet)
/private/tmp/cs329h-gcloud compute ssh cs329h-dpo-diag-20261203 "${common[@]}" \
  --command='sudo tar --warning=no-file-changed --use-compress-program="gzip -1" -cf /tmp/cs329h-results.tgz -C /opt/cs329h results bootstrap.log; sudo chmod 644 /tmp/cs329h-results.tgz'
/private/tmp/cs329h-gcloud compute scp cs329h-dpo-diag-20261203:/tmp/cs329h-results.tgz collected/results-latest.tgz "${common[@]}"
tar -xzf collected/results-latest.tgz -C collected
