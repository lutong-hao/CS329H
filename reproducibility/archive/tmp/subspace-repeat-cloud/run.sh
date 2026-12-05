#!/bin/bash
set -euo pipefail
cd /home/gabrielvisotsky/subspace-repeat-20261205
exec > run.log 2>&1
trap 'status=$?; printf "%s\n" "$status" > exit-code' EXIT
python3 - <<'PY'
import hashlib,json
from pathlib import Path
manifest=json.loads(Path('payload-sha256.json').read_text())
for path,expected in manifest.items():
 assert hashlib.sha256(Path(path).read_bytes()).hexdigest()==expected,path
print('Verified all uploaded code and data hashes.',flush=True)
PY
export OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONUNBUFFERED=1
export PYTHONPATH="$PWD/runtime"
/usr/bin/python3 -c 'import numpy,scipy; print("Versions",numpy.__version__,scipy.__version__,flush=True)'
timeout --signal=TERM --kill-after=30s 45m /usr/bin/python3 -u preference/repeat_subspace_linear_heads.py --out output/report-analysis-linear-20261205/evidence/repeated_folds --workers 3 --repeats 3
tar -czf repeated-results.tar.gz output/report-analysis-linear-20261205/evidence
