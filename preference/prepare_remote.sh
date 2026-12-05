#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
python3 -m venv data-env
data-env/bin/pip install --disable-pip-version-check --no-cache-dir 'pyarrow==18.1.0' 'Pillow==11.3.0'
exec nice -n 15 data-env/bin/python -u prepare.py data
