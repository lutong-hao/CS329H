"""Build an immutable startup payload; this command creates no cloud resources.

Pass a CPU-selected output/source/data directory to avoid scanning Pick-a-Pic
during paid GPU time. The launcher must enforce an independent 3-hour VM expiry.
"""
import argparse
import base64
import io
from pathlib import Path
import subprocess
import zipfile


def build(root, data, benchmark=False):
    root, data = Path(root), Path(data)
    # Validate content hashes and selection settings without model dependencies.
    from .comparisons import data as validate_data
    if benchmark:
        import tempfile
        import json
        with tempfile.TemporaryDirectory() as tmp:
            selected = validate_data(tmp, 4, 2, data/'manifest.jsonl', data/'images', allow_unlabeled=True)
            if any(len(json.loads(line)['images']) != 64 for line in selected.read_text().splitlines()):
                raise ValueError('Benchmark requires 64 distinct teacher images per prompt')
    else:
        validate_data(data.parent, 64, 8)
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, 'w', zipfile.ZIP_DEFLATED) as archive:
        for folder in ('distillation', 'synthetic'):
            for path in sorted((root / folder).rglob('*')):
                if path.is_file() and path.suffix in ('.py', '.json', '.txt', '.sh'):
                    archive.write(path, path.relative_to(root))
        for path in sorted(data.rglob('*')):
            if path.is_file():
                archive.write(path, Path('output/benchmark-input' if benchmark else 'output/source/data') / path.relative_to(data))
        archive.writestr('output/source-commit.txt', subprocess.check_output(
            ['git', 'rev-parse', 'HEAD'], cwd=root, text=True))
    payload = base64.b64encode(buffer.getvalue()).decode()
    # GCE startup metadata has a small limit. Use this file via Cloud Shell SCP
    # after VM creation; the metadata bootstrap merely waits for this payload.
    return '''#!/usr/bin/env bash
set -euo pipefail
mkdir -p /opt/pickscore-pilot
cd /opt/pickscore-pilot
exec > >(tee -a startup.log /dev/ttyS0) 2>&1
test ! -f ATTEMPTED || exit 0
touch ATTEMPTED
python3 - <<'PY'
import base64, io, zipfile
with zipfile.ZipFile(io.BytesIO(base64.b64decode('__PAYLOAD__'))) as archive:
    archive.extractall('.')
PY
set +e
# Includes dependency setup, cache downloads, geometry, and diagnostic controls.
timeout --signal=TERM --kill-after=30s 150m bash distillation/gce_pilot_run.sh
status=$?
echo "$status" > output/exit-code
# Keep logs and adapters, exclude large public caches and intermediate features.
tar -czf results.tgz --exclude='*/data/images' output startup.log
echo "PICKSCORE_PILOT_EXIT_CODE=$status"
touch DONE
exit "$status"
'''.replace('__PAYLOAD__', payload).replace('bash distillation/gce_pilot_run.sh',
    'bash distillation/gce_benchmark_run.sh' if benchmark else 'bash distillation/gce_pilot_run.sh').replace(
    "--exclude='*/data/images'", "--exclude='*/data/images' --exclude='output/benchmark-input/images'")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--benchmark', action='store_true')
    args = parser.parse_args()
    script = build(Path(__file__).resolve().parents[1], args.data, args.benchmark)
    with args.output.open('x') as stream:
        stream.write(script)
    print(args.output)


if __name__ == '__main__':
    main()
