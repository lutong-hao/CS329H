#!/usr/bin/env bash
# Diagnostic boot: preserve the experiment and keep the VM available.
set -euo pipefail
mkdir -p /opt/cs329h64
exec > >(tee -a /opt/cs329h64/inspection.log /dev/ttyS0) 2>&1
shutdown -c || true
echo 'CS329H retained-run inspection begins'
date -u
for report in /opt/cs329h64/job_exit_code.txt /opt/cs329h64/results/cloud_64d/campaign.json /opt/cs329h64/results/cloud_64d/seed0/stopped.json /opt/cs329h64/results/cloud_64d/seed0/readiness.json; do
    echo "CS329H REPORT: $report"
    if [[ -f "$report" ]]; then cat "$report"; else echo 'Not present'; fi
done
echo 'CS329H previous job log tail'
tail -n 75 /opt/cs329h64/job.log || true
echo 'CS329H disk usage'
df -h /opt/cs329h64
echo 'CS329H inspection complete; no retraining or guest shutdown scheduled.'
