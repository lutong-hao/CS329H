"""Package only experiment code/config/tests; no credentials or local datasets."""
from pathlib import Path
import argparse
import base64
import hashlib
import io
import json
import shlex
import tarfile

ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / 'output/cloud'


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', default='configs/cloud_128d.json')
    parser.add_argument('--destination', default='output/cloud')
    parser.add_argument('--remote-root', default='/opt/cs329h')
    parser.add_argument('--reuse-python', default='')
    parser.add_argument('--job-hours', type=float, default=23.5)
    args = parser.parse_args()
    if not 0 < args.job_hours < float('inf'):
        parser.error('--job-hours must be positive and finite')
    config = json.loads((ROOT / args.config).read_text())
    dimension = config['base_config']['dim']
    DEST = ROOT / args.destination
    DEST.mkdir(parents=True, exist_ok=True)
    files = sorted(list((ROOT / 'synthetic').glob('*.py')) + list((ROOT / 'tests').glob('*.py')) +
                   list((ROOT / 'configs').glob('*.json')))
    memory = io.BytesIO()
    with tarfile.open(fileobj=memory, mode='w:gz') as archive:
        for path in files:
            archive.add(path, arcname=str(path.relative_to(ROOT)), recursive=False)
    payload = memory.getvalue()
    (DEST / 'experiment.tar.gz').write_bytes(payload)
    encoded = base64.b64encode(payload).decode()
    settings = '\n'.join(f'export {key}={shlex.quote(str(value))}' for key, value in {
        'CS329H_RUN_ROOT': args.remote_root,
        'CS329H_CONFIG': args.config,
        'CS329H_RESULT_NAME': f'cloud_{dimension}d',
        'CS329H_ARCHIVE_NAME': f'results-cloud{dimension}d.tar.gz',
        'CS329H_REUSE_PYTHON': args.reuse_python,
        'CS329H_JOB_HOURS': args.job_hours,
        'CS329H_JOB_TIMEOUT_SECONDS': int(args.job_hours * 3600),
    }.items())
    script = '''#!/usr/bin/env bash
set -euo pipefail
''' + settings + '''
mkdir -p "$CS329H_RUN_ROOT"
exec > >(tee -a "$CS329H_RUN_ROOT/job.log" /dev/ttyS0) 2>&1
if [[ -e "$CS329H_RUN_ROOT/launch.started" ]]; then
    echo "CS329H startup already ran; no retraining. VM remains available for retained results."
    exit 0
fi
touch "$CS329H_RUN_ROOT/launch.started"
echo "CS329H bootstrap starting"
base64 -d > "$CS329H_RUN_ROOT/experiment.tar.gz" <<'CS329H_PAYLOAD'
''' + encoded + '''
CS329H_PAYLOAD
tar -xzf "$CS329H_RUN_ROOT/experiment.tar.gz" -C "$CS329H_RUN_ROOT"
''' + (ROOT / 'scripts/cloud_startup_tail.sh').read_text()
    (DEST / 'startup.sh').write_text(script)
    manifest = {'config': args.config, 'dim': dimension, 'rank': config['base_config']['rank'],
                'remote_root': args.remote_root, 'reuse_python': args.reuse_python,
                'job_hours': args.job_hours, 'shutdown_on_job_exit': False,
                'files': [str(p.relative_to(ROOT)) for p in files],
                'archive_bytes': len(payload), 'startup_bytes': len(script.encode()),
                'archive_sha256': hashlib.sha256(payload).hexdigest(),
                'startup_sha256': hashlib.sha256(script.encode()).hexdigest()}
    assert len(script.encode()) < 256 * 1024, 'Startup metadata exceeds per-value limit'
    (DEST / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    print(json.dumps({k: v for k, v in manifest.items() if k != 'files'}, indent=2))


if __name__ == '__main__':
    main()
