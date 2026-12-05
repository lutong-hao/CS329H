"""Download only pinned evaluation shards, checking their published LFS hashes."""
import concurrent.futures
import hashlib
import json
import subprocess
from pathlib import Path


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def fetch(spec):
    out = Path('downloads') / Path(spec['file']).name
    if not out.exists() or digest(out) != spec['sha256']:
        stage = out.with_suffix(out.suffix + '.tmp')
        url = f"https://huggingface.co/datasets/{spec['repo']}/resolve/{spec['revision']}/{spec['file']}"
        subprocess.run(['curl', '-fLsS', '--retry', '5', '--retry-all-errors',
                        '--connect-timeout', '20', '--max-time', '1800', '-o', str(stage), url], check=True)
        assert stage.stat().st_size == spec['bytes']
        assert digest(stage) == spec['sha256'], f'Hash mismatch: {out}'
        stage.replace(out)
    print('VERIFIED_DOWNLOAD', out, out.stat().st_size, flush=True)


if __name__ == '__main__':
    Path('downloads').mkdir(exist_ok=True)
    specs = json.loads(Path('downloads.json').read_text())
    with concurrent.futures.ThreadPoolExecutor(3) as pool:
        list(pool.map(fetch, specs))
    Path('downloads-complete').touch()
