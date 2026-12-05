#!/usr/bin/env bash
# Appended after the experiment archive is unpacked by build_cloud_bundle.py.
set -euo pipefail
cd "$CS329H_RUN_ROOT"
export DEBIAN_FRONTEND=noninteractive
export PIP_NO_CACHE_DIR=1
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=1
export MPLCONFIGDIR="$CS329H_RUN_ROOT/.mplconfig"
export PYTHONDONTWRITEBYTECODE=1
finish() {
    status=$?
    trap - EXIT
    printf '%s\n' "$status" > "$CS329H_RUN_ROOT/job_exit_code.txt"
    if [[ -d results ]]; then
        tar -czf "$CS329H_RUN_ROOT/$CS329H_ARCHIVE_NAME" results job_exit_code.txt job.log || true
    fi
    echo "CS329H campaign stopped with exit code $status; checkpoints remain on the boot disk and VM stays running."
    sync
}
trap finish EXIT
if [[ -n "$CS329H_REUSE_PYTHON" && -x "$CS329H_REUSE_PYTHON" ]]; then
    CS329H_PYTHON="$CS329H_REUSE_PYTHON"
else
    apt-get update -qq
    apt-get install -y --no-install-recommends python3-venv ca-certificates
    python3 -m venv .venv
    CS329H_PYTHON="$CS329H_RUN_ROOT/.venv/bin/python"
    "$CS329H_PYTHON" -m pip install --no-cache-dir 'pip<26'
    "$CS329H_PYTHON" -m pip install --no-cache-dir 'numpy==1.26.4' 'torch==2.2.2+cpu' --extra-index-url https://download.pytorch.org/whl/cpu
    "$CS329H_PYTHON" -m pip install --no-cache-dir 'geomloss==0.2.6' 'matplotlib==3.9.2'
fi
"$CS329H_PYTHON" -m unittest discover -s tests -v
"$CS329H_PYTHON" -m synthetic.highdim --config "$CS329H_CONFIG" --seed 0 --smoke --output results/vm_smoke
# The separate Compute Engine runtime cap must be configured when deploying.
timeout --signal=TERM --kill-after=30s "$CS329H_JOB_TIMEOUT_SECONDS" "$CS329H_PYTHON" -m synthetic.cloud_campaign --config "$CS329H_CONFIG" --output "results/$CS329H_RESULT_NAME" --max-hours "$CS329H_JOB_HOURS"
