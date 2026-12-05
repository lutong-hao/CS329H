"""Select anchors before streaming the official split gzip archive; retain only selected images."""
import argparse
import collections
import hashlib
import json
import random
import tarfile
import time
import urllib.request
from pathlib import Path

REV = '5ac4b5b5f2ef42c4613dec612473170b131552db'
BASE = f'https://huggingface.co/datasets/MizzenAI/HPDv3/resolve/{REV}/'


class Parts:
    def __init__(self):
        self.part = 0
        self.offset = 0
        self.stream = None
        self.total = 0

    def read(self, n):
        while self.part < 13:
            if self.stream is None:
                request = urllib.request.Request(BASE + f'images.tar.gz.{self.part:02d}',
                    headers={'Range': f'bytes={self.offset}-'} if self.offset else {})
                self.stream = urllib.request.urlopen(request, timeout=90)
                if self.offset and (self.stream.status != 206 or
                        not self.stream.headers['Content-Range'].startswith(f'bytes {self.offset}-')):
                    raise RuntimeError('Unsafe HTTP resume response')
                print('ARCHIVE_PART', self.part, self.offset, flush=True)
            try:
                data = self.stream.read(n)
            except (OSError, TimeoutError):
                self.stream.close(); self.stream = None
                continue
            if data:
                self.offset += len(data); self.total += len(data)
                return data
            self.stream.close(); self.stream = None
            self.part += 1; self.offset = 0
        return b''


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--out', type=Path, default=Path('/opt/siglip-attention/hpdv3-geometry'))
    p.add_argument('--prompts', type=int, default=256)
    p.add_argument('--select-only', action='store_true')
    a = p.parse_args(); out = a.out; out.mkdir(parents=True, exist_ok=True)
    meta = out/'test.json'
    if not meta.exists(): meta.write_bytes(urllib.request.urlopen(BASE+'test.json', timeout=90).read())
    rows = json.loads(meta.read_text()); groups = collections.defaultdict(list)
    for i, row in enumerate(rows): groups[row['prompt']].append((i, row))
    rng = random.Random(32918); prompts = sorted(groups); rng.shuffle(prompts)
    assert len(prompts) >= a.prompts
    anchors = []
    for prompt in prompts[:a.prompts]:
        i, row = rng.choice(groups[prompt])
        for j in (1, 2):
            anchors.append(dict(prompt=prompt, image=row[f'path{j}'], pair_id=f'hpdv3-test-{i}',
                generator=row[f'model{j}'], preferred=j == 1, dataset='HPDv3', split='test'))
    target = out/'anchors.jsonl'
    content = ''.join(json.dumps(r)+'\n' for r in anchors)
    if target.exists(): assert target.read_text() == content
    target.write_text(content)
    protocol = dict(dataset='MizzenAI/HPDv3', revision=REV, seed=32918,
        selection='Uniform distinct test prompts, then one uniformly sampled comparison per prompt, both images retained',
        prompt_count=a.prompts, image_count=len(anchors), test_metadata_sha256=hashlib.sha256(meta.read_bytes()).hexdigest(),
        source_counts=dict(collections.Counter(r['generator'] for r in anchors)),
        limitations='Observed comparison anchors; not teacher/original-student samples. Changes prompt and image distributions together.')
    (out/'data-protocol.json').write_text(json.dumps(protocol, indent=2))
    print('SELECTED', json.dumps(protocol), flush=True)
    if a.select_only: return
    wanted = {r['image'] for r in anchors}
    for name in wanted:
        assert Path(name).parts[0] == 'images' and len(Path(name).parts) == 2
    pending = {name for name in wanted if not (out/name).exists()}
    if pending:
        source = Parts(); start = last = time.monotonic()
        with tarfile.open(fileobj=source, mode='r|gz', bufsize=1024*1024) as archive:
            for entry in archive:
                name = entry.name.removeprefix('./')
                if name in pending:
                    assert entry.isfile() and entry.size < 30_000_000
                    dest = out/name; dest.parent.mkdir(exist_ok=True)
                    data = archive.extractfile(entry).read()
                    assert len(data) == entry.size
                    dest.with_suffix('.tmp').write_bytes(data)
                    dest.with_suffix('.tmp').replace(dest); pending.remove(name)
                now = time.monotonic()
                if now-last > 45:
                    progress = dict(found=len(wanted)-len(pending), total=len(wanted),
                        compressed_gb=source.total/1e9, seconds=now-start)
                    (out/'download-progress.json').write_text(json.dumps(progress))
                    print('DOWNLOAD', json.dumps(progress), flush=True); last=now
                if not pending: break
        if pending: raise RuntimeError(f'Missing {len(pending)} selected images')
    from PIL import Image
    checks = {}
    for name in sorted(wanted):
        path=out/name
        with Image.open(path) as image: image.verify()
        checks[name] = hashlib.sha256(path.read_bytes()).hexdigest()
    (out/'image-sha256.json').write_text(json.dumps(checks, indent=2))
    (out/'data-complete').touch()
    print('HPDV3_DATA_COMPLETE', len(wanted), flush=True)


if __name__ == '__main__': main()
