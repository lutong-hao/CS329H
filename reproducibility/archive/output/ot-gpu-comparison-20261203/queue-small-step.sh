#!/bin/bash
set -euo pipefail
limit=1796379612
while ! test -f /opt/cs329h/results/tail.finished; do
  if test "$((limit-$(date +%s)))" -lt 2500; then exit 3; fi
  sleep 10
done
exec /bin/bash /opt/cs329h/run-small-step.sh
