#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 PYTHONUNBUFFERED=1
PYBIN=/opt/cs329h64/.venv/bin/python
source64=/opt/cs329h64_continue/results/cloud_64d
exec 9>campaign.lock
flock -n 9 || exit 2
trap 'echo "Exit code $? at $(date -u)"' EXIT
for seed in 0 1 2; do
    "$PYBIN" -m synthetic.oracle_replay --seed "$seed" --source "$source64" --output results/oracle64
done
for seed in 0 1 2; do
    "$PYBIN" -m synthetic.highdim --seed "$seed" --config configs/cloud_32d_paired.json --output results/learned32
    "$PYBIN" -m synthetic.oracle_replay --seed "$seed" --source results/learned32 --output results/oracle32
done
