"""Index labeled upstream rows, then reproducibly rank new comparison candidates.

Reads only parquet metadata columns over HTTP ranges; never downloads JPEG columns.
The output is a candidate plan, NOT a training manifest. Pixel-level overlap and
duplicate checks must still pass when the selected images are materialized.
"""
import argparse
import concurrent.futures
import gzip
import hashlib
import io
import json
import os
from pathlib import Path
import re
import time
import threading
import unicodedata

REPO = 'liuhuohuo2/pick-a-pic-v2'
REV = 'f602d48e244a68f04e9bcb6ca2a9ed5bcb578576'
PARENT_SHA = '498f0fe9a890a66cb218421474b20bb34c0a6a91303a99bf8eaad80a5b5d355b'
COLS = ['caption', 'has_label', 'label_0', 'label_1', 'image_0_uid',
        'image_1_uid', 'model_0', 'model_1']
RESOLVE_LOCK = threading.Lock()
NEXT_RESOLVE = 0.0


class RangeReader(io.RawIOBase):
    """Resolve the public file once, then read bounded ranges directly from CDN."""
    def __init__(self, url, size):
        global NEXT_RESOLVE
        import requests
        self.session = requests.Session()
        for attempt in range(5):
            # Rate-limit Hub resolution globally; range reads use the returned CDN URL.
            with RESOLVE_LOCK:
                time.sleep(max(0, NEXT_RESOLVE-time.monotonic()))
                response = self.session.head(url, allow_redirects=True, timeout=30)
                NEXT_RESOLVE = time.monotonic()+1.0
                if response.status_code == 429:
                    retry = response.headers.get('Retry-After', '300')
                    seconds = max(60, int(retry)) if retry.isdigit() else 300
                    NEXT_RESOLVE = time.monotonic()+seconds
                    print(json.dumps(dict(phase='source_rate_limit_backoff',seconds=seconds)),flush=True)
                    response.close()
                    continue
                response.raise_for_status()
                break
        else:
            raise IOError('Source rate limit persisted after five backoff windows')
        self.url = response.url
        self.size = size
        self.position = 0

    def readable(self): return True
    def seekable(self): return True
    def tell(self): return self.position

    def seek(self, offset, whence=0):
        base = {0:0, 1:self.position, 2:self.size}[whence]
        self.position = base + offset
        if self.position < 0: raise ValueError('Negative seek')
        return self.position

    def read(self, size=-1):
        end = self.size if size < 0 else min(self.size, self.position+size)
        if end <= self.position: return b''
        start = self.position
        response = self.session.get(self.url, headers={'Range':f'bytes={start}-{end-1}'}, timeout=60)
        response.raise_for_status()
        if response.status_code != 206 or not response.headers.get('Content-Range','').startswith(f'bytes {start}-{end-1}/'):
            raise IOError('Server did not honor the requested byte range')
        result = response.content
        if len(result) != end-start: raise IOError('Incomplete byte range')
        self.position = end
        return result

    def readinto(self, buffer):
        value = self.read(len(buffer)); buffer[:len(value)] = value; return len(value)

    def close(self):
        self.session.close()
        super().close()


def write_json(path, value):
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, indent=2) + '\n')
    tmp.replace(path)


def uid_pair(uids):
    return hashlib.sha256(json.dumps(sorted(uids)).encode()).hexdigest()


def eligible(raw, blocked_prompts, blocked_uids, existing_pairs):
    labels = raw['label_0'], raw['label_1']
    if not raw['has_label'] or labels not in [(0, 1), (1, 0)]:
        return None
    prompt = ' '.join(unicodedata.normalize('NFKC', raw['caption'] or '').split())
    uids = [raw['image_0_uid'], raw['image_1_uid']]
    if not prompt or not all(uids) or uids[0] == uids[1]:
        return None
    if prompt.casefold() in blocked_prompts or set(uids) & blocked_uids:
        return None
    key = uid_pair(uids)
    if key in existing_pairs:
        return None
    return dict(prompt=prompt, prompt_key=prompt.casefold(), uids=uids,
                label=int(labels[0]), generators=[raw['model_0'], raw['model_1']],
                uid_pair=key)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--parent', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--add', type=int, default=300000)
    p.add_argument('--seed', type=int, default=329360)
    p.add_argument('--workers', type=int, default=8)
    p.add_argument('--limit-shards', type=int, default=0, help='Smoke only; cannot produce a production plan')
    a = p.parse_args()
    assert a.add > 0 and 1 <= a.workers <= 32
    parent_bytes = a.parent.read_bytes()
    assert hashlib.sha256(parent_bytes).hexdigest() == PARENT_SHA
    parent = [json.loads(l) for l in parent_bytes.splitlines()]
    assert {s: sum(r['split'] == s for r in parent) for s in ['train', 'validation', 'test']} == dict(train=60000, validation=6000, test=2000)
    heldout = [r for r in parent if r['split'] != 'train']
    blocked_prompts = {r['prompt_key'] for r in heldout}
    blocked_uids = {u for r in heldout for u in r['uids']}
    existing_pairs = {uid_pair(r['uids']) for r in parent}
    a.out.mkdir(parents=True, exist_ok=True)
    config = dict(repo=REPO, revision=REV, parent_sha=PARENT_SHA, seed=a.seed,
                  additional_comparisons=a.add, limit_shards=a.limit_shards)
    cfg = a.out / 'config.json'
    if cfg.exists():
        assert json.loads(cfg.read_text()) == config, 'Output belongs to a different sampling plan'
    else:
        write_json(cfg, config)
    from huggingface_hub import HfApi
    import pyarrow.parquet as pq
    entries = sorted([r for r in HfApi().list_repo_tree(REPO, repo_type='dataset', revision=REV, path_in_repo='data')
                      if re.fullmatch(r'data/train-.*\.parquet', r.path)], key=lambda r: r.path)
    total_bytes = sum(r.size for r in entries)
    all_shard_count = len(entries)
    if a.limit_shards:
        entries = entries[:a.limit_shards]
    started = time.monotonic()

    def scan(entry):
        dest = a.out / (Path(entry.path).stem + '.jsonl.gz')
        if dest.exists():
            return dest
        last = None
        for attempt in range(4):
            try:
                with RangeReader(f'https://huggingface.co/datasets/{REPO}/resolve/{REV}/{entry.path}', entry.size) as stream:
                    table = pq.ParquetFile(stream).read(columns=COLS, use_threads=False)
                tmp = dest.with_suffix('.tmp')
                with gzip.open(tmp, 'wt') as f:
                    for i, raw in enumerate(table.to_pylist()):
                        row = eligible(raw, blocked_prompts, blocked_uids, existing_pairs)
                        if row is not None:
                            row.update(shard=entry.path, source_row=i)
                            f.write(json.dumps(row) + '\n')
                tmp.replace(dest)
                return dest
            except Exception as error:
                last = error
                time.sleep(min(2**attempt, 8))
        raise RuntimeError(f'Cannot index {entry.path}') from last

    with concurrent.futures.ThreadPoolExecutor(max_workers=a.workers) as pool:
        futures = [pool.submit(scan, entry) for entry in entries]
        for count, future in enumerate(concurrent.futures.as_completed(futures), 1):
            future.result()  # Fail rather than silently sample only successful shards.
            progress = dict(phase='metadata_index', shards_done=count, shards_total=len(entries),
                            seconds=time.monotonic()-started, status='running')
            write_json(a.out / 'progress.json', progress)
            print(json.dumps(progress), flush=True)
    seen = set()
    candidates = []
    for entry in entries:
        with gzip.open(a.out / (Path(entry.path).stem + '.jsonl.gz'), 'rt') as f:
            for line in f:
                row = json.loads(line)
                key = row['uid_pair']
                if key in seen:
                    continue
                seen.add(key)
                row['random_priority'] = hashlib.sha256(f'{a.seed}/{key}'.encode()).hexdigest()
                candidates.append(row)
    candidates.sort(key=lambda r: (r['random_priority'], r['uid_pair']))
    if not a.limit_shards and len(candidates) < a.add:
        raise RuntimeError(f'Only {len(candidates)} eligible unique UID pairs; need {a.add}')
    dest = a.out / 'ranked-candidates.jsonl.gz'
    tmp = dest.with_suffix('.tmp')
    with gzip.open(tmp, 'wt') as f:
        for row in candidates:
            f.write(json.dumps(row) + '\n')
    tmp.replace(dest)
    selected = candidates[:a.add]
    known_images = {u for r in parent for u in r['uids']}
    new_images = {u for r in selected for u in r['uids']} - known_images
    new_texts = {r['prompt'] for r in selected} - {r['prompt'] for r in parent}
    report = dict(**config, status='smoke_complete' if a.limit_shards else 'candidate_plan_ready',
                  total_source_shards=all_shard_count, source_image_shards_bytes=total_bytes,
                  eligible_unique_uid_pairs=len(candidates), provisional_selected=len(selected),
                  provisional_new_image_uids=len(new_images), provisional_new_prompts=len(new_texts),
                  provisional_feature_bytes=len(new_images)*1329408 + len(new_texts)*149824,
                  sampling='seeded hash priority without replacement over eligible unique unordered upstream UID pairs; no prompt cap',
                  tie_policy='exclude ties and unlabeled rows, matching existing binary reward training',
                  source_scope='official upstream training split only',
                  pending_checks=['image decoding', 'decoded-pixel heldout overlap', 'existing/duplicate decoded-pixel pairs', 'refill from remaining ranked candidates'],
                  final_manifest_ready=False, seconds=time.monotonic()-started)
    write_json(a.out / 'report.json', report)
    print(json.dumps(report), flush=True)


if __name__ == '__main__':
    main()
