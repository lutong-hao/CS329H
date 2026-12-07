from pathlib import Path
import sys
import json
import concurrent.futures

root = Path(sys.argv[1]).expanduser().resolve()
root.mkdir(parents=True, exist_ok=True)
versions = {
    'MizzenAI/HPSv3': '4f81e3e09edd82fe3c5f636444c721b592a735ca',
    'Qwen/Qwen2-VL-7B-Instruct': 'eed13092ef92e448dd6875b2a00151bd3f7db0ac',
}
from huggingface_hub import snapshot_download


def fetch(item):
    repo, sha = item
    allow = (
        ['HPSv3.safetensors', 'config.json']
        if repo.startswith('MizzenAI')
        else ['*.json', '*.txt', '*.safetensors']
    )
    print('Fetching', repo, sha, flush=True)
    path = snapshot_download(
        repo_id=repo, revision=sha, allow_patterns=allow, cache_dir=str(root / 'weights'), max_workers=3
    )
    print('Ready', repo, path, flush=True)
    return repo, path


with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
    paths = dict(pool.map(fetch, versions.items()))
(root / 'weight-paths.json').write_text(json.dumps(paths, indent=2))
