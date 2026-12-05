"""Build a self-contained startup script locally; does not provision resources."""
import base64
import argparse
import io
from pathlib import Path
import zipfile


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--runner', choices=['smoke', 'spectrum'], default='smoke')
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        for path in sorted((root / "distillation").rglob("*")):
            if path.is_file() and path.suffix in {".py", ".sh", ".txt", ".json", ".jsonl"}:
                archive.write(path, path.relative_to(root))
        for name in ("synthetic/__init__.py", "synthetic/transport.py"):
            archive.write(root / name, name)
    encoded = base64.b64encode(buffer.getvalue()).decode()
    startup = '''#!/usr/bin/env bash
set -euo pipefail
mkdir -p /opt/cs329h-distillation-check
cd /opt/cs329h-distillation-check
exec > >(tee -a startup.log /dev/ttyS0) 2>&1
# Bound the workload as well as the independent GCE one-hour lifetime.
if [[ -f ATTEMPTED ]]; then
  echo 'Already attempted; will not repeat a paid run'
  exit 0
fi
touch ATTEMPTED
python3 - <<'PY'
import base64, io, zipfile
payload = "__PAYLOAD__"
with zipfile.ZipFile(io.BytesIO(base64.b64decode(payload))) as z:
    z.extractall('.')
PY
set +e
timeout --signal=TERM --kill-after=30s 45m bash distillation/gce_run.sh
status=$?
echo "$status" > exit-code
echo "DISTILLATION_EXIT_CODE=$status"
# Do not restart or provision replacements. The controller downloads results and
# deletes this disposable VM; GCE deletes it at 60 minutes even if we disconnect.
exit "$status"
'''.replace("__PAYLOAD__", encoded)
    if args.runner == 'spectrum':
        startup = startup.replace('45m bash distillation/gce_run.sh',
                                  '50m bash distillation/gce_spectrum_run.sh')
    destination = root / ('output/distillation/gce-spectrum' if args.runner == 'spectrum'
                          else 'output/distillation/gce-check')
    destination.mkdir(parents=True, exist_ok=True)
    (destination / "startup.sh").write_text(startup)
    print(destination / "startup.sh")


if __name__ == "__main__":
    main()
