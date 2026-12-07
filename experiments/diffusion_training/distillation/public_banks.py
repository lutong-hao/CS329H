"""Deterministic grouped SDXL banks from pinned Pick-a-Pic training metadata.

``plan`` reads metadata only. ``materialize`` projects selected image columns
from remote Parquet row groups, checks explicit HTTP ranges and a transfer
budget, and keeps only selected JPEGs. No image is replicated to fill a bank.
SD1.5 geometry anchors are generated later, never added to teacher targets.
"""
from __future__ import annotations

import argparse
import base64
from collections import Counter, defaultdict
from contextlib import contextmanager
import hashlib
import io
import json
from pathlib import Path
import re
import time
import unicodedata

DATASET = 'liuhuohuo2/pick-a-pic-v2'
REVISION = 'f602d48e244a68f04e9bcb6ca2a9ed5bcb578576'
METADATA_COLUMNS = ('caption', 'model_0', 'model_1', 'image_0_uid', 'image_1_uid',
                    'has_label', 'label_0', 'label_1')
SCHEMA_VERSION = 1


def normalized(prompt):
    return ' '.join(unicodedata.normalize('NFKC', prompt or '').split()).casefold()


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'),
                                    allow_nan=False).encode()).hexdigest()


def file_sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + '\n')
    temporary.replace(path)


def write_jsonl(path, records):
    path = Path(path)
    temporary = path.with_name(path.name + '.tmp')
    with temporary.open('w') as stream:
        for record in records:
            stream.write(json.dumps(record, sort_keys=True, allow_nan=False) + '\n')
    temporary.replace(path)


def read_jsonl(path):
    with Path(path).open() as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


def stable_order(seed, kind, value):
    return hashlib.sha256(f'{seed}:{kind}:{value}'.encode()).hexdigest()


def request_settings(train_prompts=5000, eval_prompts=500, test_prompts=0,
                     min_teacher_images=16, max_teacher_images=32, seed=329):
    for name, value, minimum in (
            ('train_prompts', train_prompts, 1), ('eval_prompts', eval_prompts, 0),
            ('test_prompts', test_prompts, 0), ('min_teacher_images', min_teacher_images, 2),
            ('max_teacher_images', max_teacher_images, 2), ('seed', seed, 0)):
        if type(value) is not int or value < minimum:
            raise ValueError(f'{name} must be an integer >= {minimum}')
    if min_teacher_images > max_teacher_images:
        raise ValueError('min_teacher_images must not exceed max_teacher_images')
    return dict(dataset=DATASET, dataset_revision=REVISION, source_split='train',
                train_prompts=train_prompts, eval_prompts=eval_prompts,
                test_prompts=test_prompts, min_teacher_images=min_teacher_images,
                max_teacher_images=max_teacher_images, seed=seed,
                generator_prefix='stable-diffusion-xl', schema_version=SCHEMA_VERSION)


def select_banks(metadata_rows, *, excluded_prompt_keys=(), **settings):
    """Select banks from a COMPLETE metadata scan, independent of input order.

    Rows contain the eight metadata columns and ``_source`` with shard, row
    (zero based within that shard), and optionally shard_size. Exclude UIDs seen
    under multiple normalized prompts or generator labels anywhere in the scan.
    Unlabeled/tied comparisons can contribute images, but pair labels remain
    explicit in a separate provenance bank and are never invented for OT.
    """
    request = request_settings(**settings)
    excluded_prompt_keys = set(excluded_prompt_keys)
    groups, owners, conflicts = {}, {}, set()
    pairs = []
    scanned = 0
    for row in metadata_rows:
        scanned += 1
        if any(column not in row for column in METADATA_COLUMNS):
            raise ValueError('Missing required public metadata columns')
        source = row.get('_source')
        if not isinstance(source, dict) or not isinstance(source.get('shard'), str):
            raise ValueError('Each metadata row requires a shard/row source locator')
        if type(source.get('row')) is not int or source['row'] < 0:
            raise ValueError('Invalid source row locator')
        key = normalized(row['caption'])
        # Empty prompts still establish that an ID occurs elsewhere.
        uids, models = [], []
        for side in (0, 1):
            uid, model = row[f'image_{side}_uid'], row[f'model_{side}']
            uids.append(uid)
            models.append(model)
            if not isinstance(uid, str) or not uid:
                continue
            owner = (key, model)
            if uid in owners and owners[uid] != owner:
                conflicts.add(uid)
            else:
                owners[uid] = owner
            if not key or not isinstance(model, str) or not model.startswith(request['generator_prefix']):
                continue
            group = groups.setdefault(key, dict(prompt=row['caption'], images={}))
            group['prompt'] = min(group['prompt'], row['caption'])
            locator = dict(shard=source['shard'], row=source['row'], side=side)
            if 'shard_size' in source:
                locator['shard_size'] = source['shard_size']
            item = dict(uid=uid, generator=model, locator=locator)
            old = group['images'].get(uid)
            order = lambda image: (image['locator']['shard'], image['locator']['row'], image['locator']['side'])
            if old is None or order(item) < order(old):
                group['images'][uid] = item
        if (key and all(isinstance(m, str) and m.startswith(request['generator_prefix']) for m in models)
                and all(isinstance(u, str) and u for u in uids) and uids[0] != uids[1]):
            pairs.append(dict(prompt_key=key, uids=uids, generators=models,
                              has_label=bool(row['has_label']),
                              label_0=row['label_0'], label_1=row['label_1'],
                              source=dict(shard=source['shard'], row=source['row'])))
    eligible = {}
    for key, group in groups.items():
        images = [item for uid, item in group['images'].items() if uid not in conflicts]
        if key not in excluded_prompt_keys and len(images) >= request['min_teacher_images']:
            images.sort(key=lambda item: stable_order(request['seed'], 'image', key + ':' + item['uid']))
            eligible[key] = dict(prompt=group['prompt'], prompt_key=key,
                                 available_teacher_images=len(images),
                                 images=images[:request['max_teacher_images']])
    wanted = request['train_prompts'] + request['eval_prompts'] + request['test_prompts']
    if len(eligible) < wanted:
        raise ValueError(f'Only {len(eligible)} eligible prompts; requested {wanted}')
    # Prefer full-sized banks, but do not prefer 200-image prompts over 32-image
    # prompts: both supply the same capped teacher bank. Then randomize splits
    # independently, so rich prompts are not all assigned to the training set.
    keys = sorted(eligible, key=lambda key: (-len(eligible[key]['images']),
                  stable_order(request['seed'], 'selection', key)))[:wanted]
    keys.sort(key=lambda key: stable_order(request['seed'], 'split', key))
    banks = []
    for i, key in enumerate(keys):
        split = ('train' if i < request['train_prompts'] else
                 'heldout' if i < request['train_prompts'] + request['eval_prompts'] else 'finaltest')
        banks.append(dict(eligible[key], split=split, prompt_id=i))
    selected = {row['prompt_key']: {item['uid'] for item in row['images']} for row in banks}
    pair_rows = [p for p in pairs if p['prompt_key'] in selected and set(p['uids']) <= selected[p['prompt_key']]]
    pair_rows.sort(key=lambda p: (p['prompt_key'], p['source']['shard'], p['source']['row']))
    report = dict(request=request, scanned_rows=scanned, eligible_prompts=len(eligible),
                  excluded_cross_prompt_or_model_conflict_uids=len(conflicts),
                  excluded_prompt_keys=len(excluded_prompt_keys),
                  selected_prompts=len(banks), selected_images=sum(len(b['images']) for b in banks),
                  counts_by_split=dict(Counter(b['split'] for b in banks)),
                  teacher_count_histogram=dict(Counter(len(b['images']) for b in banks)),
                  preserved_original_pair_records=len(pair_rows),
                  image_validation_performed=False,
                  selection_policy='Descending min(valid available images, teacher cap), seeded hash tie-break; independent seeded split ordering and image UID ordering. No reward-based selection.',
                  limitations=['SDXL family includes beta versions, not exclusively SDXL 1.0.',
                      'Metadata IDs do not establish decoded-pixel uniqueness or accessibility.',
                      'Frequent-prompt subset; not representative of the full public prompt distribution.',
                      'All splits originate from public training data; no reward-model pretraining exclusion is claimed.'])
    return banks, pair_rows, report


def source_items(index):
    """Read the complete, validated shard index used by both acquisition stages."""
    return training_shards(json.loads(Path(index).read_text()))


def training_shards(items):
    """Require one positive-size Parquet file for each shard of the pinned split."""
    selected = [item for item in items if item.get('path', '').startswith('data/train-')
                and item['path'].endswith('.parquet')]
    if not selected or len({i['path'] for i in selected}) != len(selected):
        raise ValueError('Source index must contain unique training Parquet shard entries')
    indices = []
    for item in selected:
        if type(item.get('size')) is not int or item['size'] <= 0:
            raise ValueError('Every source shard needs a positive size')
        match = re.fullmatch(r'data/train-(\d{5})-of-00645-[0-9a-f]+\.parquet', item['path'])
        if not match:
            raise ValueError('Source index does not match the pinned 645-shard training split')
        indices.append(int(match.group(1)))
    if sorted(indices) != list(range(645)):
        raise ValueError('A complete 645-shard index is required to check cross-prompt UID reuse')
    return sorted(selected, key=lambda item: item['path'])


def fetch_source_index(output):
    """Discover all training shards in the public revision before publishing the index."""
    from huggingface_hub import HfApi

    files = HfApi(token=False).list_repo_tree(
        DATASET, repo_type='dataset', revision=REVISION, path_in_repo='data')
    items = training_shards([dict(path=f.path, size=f.size) for f in files
                            if f.path.startswith('data/train-') and f.path.endswith('.parquet')])
    output = Path(output)
    if output.exists():
        if source_items(output) != items:
            raise ValueError(f'Existing index differs from the public revision: {output}')
    else:
        atomic_json(output, items)
    return output


def cached_metadata_rows(cache, items):
    import pyarrow.parquet as pq
    for item in items:
        path = Path(cache) / Path(item['path']).name
        if not path.is_file():
            raise ValueError(f'Incomplete metadata cache: {path.name} is missing')
        table = pq.read_table(path, columns=list(METADATA_COLUMNS))
        for i, row in enumerate(table.to_pylist()):
            row['_source'] = dict(shard=item['path'], row=i, shard_size=item['size'])
            yield row


class TransferBudget:
    """Persist reserved bytes BEFORE each request, conservatively counting retries."""
    def __init__(self, path, limit_bytes, identity):
        self.path, self.limit, self.identity = Path(path), limit_bytes, identity
        self.used = 0
        if self.path.exists():
            old = json.loads(self.path.read_text())
            if old['identity'] != identity:
                raise ValueError('Transfer receipt belongs to another plan')
            self.used = old['reserved_bytes']

    def reserve(self, size):
        if self.used + size > self.limit:
            raise ValueError(f'Transfer budget exceeded: {self.used + size} > {self.limit} bytes; '
                             'resume with a deliberately larger --max-transfer-gib')
        self.used += size
        atomic_json(self.path, dict(identity=self.identity, reserved_bytes=self.used,
                                  limit_bytes=self.limit,
                                  meaning='Upper bound of requested ranges; includes failed/retried reservations.'))


class RangeFile(io.RawIOBase):
    """Seekable public source which NEVER accepts a full-file HTTP fallback."""
    def __init__(self, item, budget, *, max_range_bytes=512 * 1024 * 1024):
        import requests
        self.url = f'https://huggingface.co/datasets/{DATASET}/resolve/{REVISION}/{item["path"]}'
        self.size, self.pos = item['size'], 0
        self.session = requests.Session()
        self.budget, self.max_range_bytes = budget, max_range_bytes
        self.cache = []

    def readable(self): return True
    def seekable(self): return True
    def tell(self): return self.pos

    def seek(self, offset, whence=0):
        if whence not in (0, 1, 2):
            raise ValueError('Invalid seek origin')
        position = offset if whence == 0 else self.pos + offset if whence == 1 else self.size + offset
        if position < 0:
            raise ValueError('Negative seek')
        self.pos = position
        return position

    def read(self, n=-1):
        import requests
        if n < 0:
            n = self.size - self.pos
        n = min(n, self.size - self.pos)
        if n <= 0:
            return b''
        if n > self.max_range_bytes:
            raise ValueError(f'Refusing oversized HTTP range: {n} bytes')
        start, end = self.pos, self.pos + n - 1
        for lo, data in self.cache:
            if lo <= start and end < lo + len(data):
                self.pos += n
                return data[start - lo:end - lo + 1]
        expected = f'bytes {start}-{end}/{self.size}'
        for attempt in range(4):
            self.budget.reserve(n)
            try:
                with self.session.get(self.url + f'?bank_range={start}-{end}',
                        headers={'Range': f'bytes={start}-{end}', 'Accept-Encoding': 'identity'},
                        timeout=(15, 120), stream=True) as response:
                    response.raise_for_status()
                    if response.status_code != 206 or response.headers.get('Content-Range') != expected:
                        raise ValueError(f'Refusing non-exact HTTP range: {response.status_code} '
                                         f'{response.headers.get("Content-Range")}; expected {expected}')
                    data = response.raw.read(n + 1)
                    if len(data) != n:
                        raise OSError(f'Incomplete HTTP range: {len(data)} versus {n}')
                self.pos += n
                # Retain only small metadata ranges, not large image columns.
                if n <= 1024 * 1024 and sum(len(v) for _, v in self.cache) + n <= 4 * 1024 * 1024:
                    self.cache.append((start, data))
                return data
            except (requests.RequestException, OSError):
                if attempt == 3:
                    raise
                time.sleep(min(2 ** attempt, 8))
        raise AssertionError('Unreachable')

    def readinto(self, buffer):
        data = self.read(len(buffer))
        buffer[:len(data)] = data
        return len(data)

    def close(self):
        if not self.closed:
            self.session.close()
        super().close()


def download_metadata(cache, items, budget):
    """Project only eight small columns; cache locally for deterministic rescans."""
    import pyarrow.parquet as pq
    cache = Path(cache)
    cache.mkdir(parents=True, exist_ok=True)
    for i, item in enumerate(items, 1):
        target = cache / Path(item['path']).name
        if target.exists():
            continue
        with RangeFile(item, budget, max_range_bytes=16 * 1024 * 1024) as stream:
            parquet = pq.ParquetFile(stream, pre_buffer=False)
            table = parquet.read(columns=list(METADATA_COLUMNS), use_threads=False)
        temporary = target.with_suffix('.tmp')
        pq.write_table(table, temporary, compression='zstd')
        temporary.replace(target)
        if i % 10 == 0:
            print('METADATA_SHARDS', i, len(items), flush=True)


def create_plan(output, metadata_cache, index, *, exclude_manifests=(), **settings):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    items = source_items(index)
    request = request_settings(**settings)
    request['source_index_sha256'] = digest(items)
    cache_receipts = {Path(item['path']).name: file_sha(Path(metadata_cache) / Path(item['path']).name)
                      for item in items}
    request['metadata_cache_sha256'] = digest(cache_receipts)
    exclusions = set()
    request['exclude_manifest_sha256'] = sorted(file_sha(path) for path in exclude_manifests)
    for path in exclude_manifests:
        for row in read_jsonl(path):
            key = normalized(row.get('prompt', row.get('caption', '')))
            if key:
                exclusions.add(key)
    report_path = output / 'plan-report.json'
    if report_path.exists():
        old = json.loads(report_path.read_text())
        if old['request'] != request:
            raise ValueError('Existing plan request/source changed; choose another output')
        for filename, checksum in old['files'].items():
            if file_sha(output / filename) != checksum:
                raise ValueError(f'Existing plan file changed: {filename}')
        return report_path
    banks, pairs, report = select_banks(cached_metadata_rows(metadata_cache, items),
                                      excluded_prompt_keys=exclusions, **settings)
    used_shards = {item['locator']['shard'] for bank in banks for item in bank['images']}
    source_bound = sum(item['size'] for item in items if item['path'] in used_shards)
    report['request'] = request
    report['source_shards_touched'] = len(used_shards)
    report['source_shard_bytes_upper_bound_before_retries'] = source_bound
    report['transfer_note'] = ('Parquet stores base64 images in row-group column chunks; selecting a few rows '
                              'can require reading most image payloads in touched shards. Only selected images '
                              'are saved. This shard-size bound is not a disk-space estimate, and retries add transfer.')
    write_jsonl(output / 'banks-plan.jsonl', banks)
    write_jsonl(output / 'original-pairs-plan.jsonl', pairs)
    atomic_json(output / 'source-index.json', items)
    report['files'] = {name: file_sha(output / name) for name in
                       ('banks-plan.jsonl', 'original-pairs-plan.jsonl', 'source-index.json')}
    atomic_json(report_path, report)
    return report_path


def decode_image(blob):
    from PIL import Image, ImageOps
    if isinstance(blob, str):
        blob = base64.b64decode(blob, validate=True)
    if not isinstance(blob, bytes):
        raise ValueError('Image payload must be bytes or base64 text')
    with Image.open(io.BytesIO(blob)) as image:
        rgb = ImageOps.exif_transpose(image).convert('RGB')
        pixels = hashlib.sha256(str(rgb.size).encode() + rgb.tobytes()).hexdigest()
        size = list(rgb.size)
    return blob, pixels, size


def store_image(output, item, payload):
    blob, pixels, size = decode_image(payload)
    name = 'images/' + hashlib.sha256(item['uid'].encode()).hexdigest() + '.jpg'
    path = Path(output) / 'data' / name
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix('.tmp')
    temporary.write_bytes(blob)
    temporary.replace(path)
    return dict(uid=item['uid'], path=name, sha256=hashlib.sha256(blob).hexdigest(),
                decoded_sha256=pixels, size=size, locator=item['locator'],
                generator=item['generator'])


def validate_image_receipt(output, receipt, item):
    if receipt['uid'] != item['uid'] or receipt['locator'] != item['locator'] or receipt['generator'] != item['generator']:
        raise ValueError('Cached image receipt no longer matches the planned source')
    path = Path(output) / 'data' / receipt['path']
    if file_sha(path) != receipt['sha256']:
        raise ValueError('Cached selected image hash changed')
    _, pixels, size = decode_image(path.read_bytes())
    if pixels != receipt['decoded_sha256'] or size != receipt['size']:
        raise ValueError('Cached decoded-image receipt changed')


def finalize_manifest(output, banks, pairs, image_receipts, plan_sha256, min_teacher_images,
                      *, finalization_policy=None):
    """Remove all cross-prompt pixel collisions; de-duplicate within each bank.

    Failure never silently reduces the requested prompt count. If image failures
    bring a bank below the configured minimum, the caller gets a diagnostic and
    must explicitly repair the source images or use an audited cached
    finalization with a different minimum.
    """
    output = Path(output)
    pixel_prompts = defaultdict(set)
    for bank in banks:
        for item in bank['images']:
            receipt = image_receipts.get(item['uid'])
            if receipt:
                pixel_prompts[receipt['decoded_sha256']].add(bank['prompt_key'])
    cross_pixels = {pixel for pixel, keys in pixel_prompts.items() if len(keys) > 1}
    rejected, manifest = [], []
    selected_uid_map = {}
    for bank in banks:
        accepted, seen = [], set()
        for item in bank['images']:
            uid = item['uid']
            receipt = image_receipts.get(uid)
            if receipt is None:
                rejected.append(dict(prompt_id=bank['prompt_id'], uid=uid, reason='missing_or_invalid_image'))
            elif receipt['decoded_sha256'] in cross_pixels:
                rejected.append(dict(prompt_id=bank['prompt_id'], uid=uid, reason='cross_prompt_decoded_pixels'))
            elif receipt['decoded_sha256'] in seen:
                rejected.append(dict(prompt_id=bank['prompt_id'], uid=uid, reason='within_prompt_decoded_duplicate'))
            else:
                accepted.append(receipt)
                seen.add(receipt['decoded_sha256'])
        selected_uid_map[bank['prompt_key']] = {r['uid'] for r in accepted}
        manifest.append(dict(prompt=bank['prompt'], prompt_key=bank['prompt_key'],
            prompt_id=bank['prompt_id'], split=bank['split'],
            images=[r['path'] for r in accepted], image_sha256=[r['sha256'] for r in accepted],
            decoded_hashes=[r['decoded_sha256'] for r in accepted],
            uids=[r['uid'] for r in accepted], generators=[r['generator'] for r in accepted],
            winner=None, label=None, source=DATASET,
            provenance=dict(dataset_revision=REVISION, source_split='train',
                            plan_sha256=plan_sha256,
                            source_locators=[r['locator'] for r in accepted])))
    deficient = [dict(prompt_id=row['prompt_id'], split=row['split'], images=len(row['images']))
                 for row in manifest if len(row['images']) < min_teacher_images]
    audit = dict(schema_version=SCHEMA_VERSION, status='insufficient_decoded_images' if deficient else 'writing_manifests',
                 plan_sha256=plan_sha256, prompt_count=len(manifest),
                 image_count=sum(len(row['images']) for row in manifest),
                 counts_by_split=dict(Counter(row['split'] for row in manifest)),
                 teacher_count_histogram=dict(Counter(len(row['images']) for row in manifest)),
                 pixel_duplicate_policy='Exclude every cross-prompt pixel collision; retain one UID per within-prompt image.',
                 deficient_prompts=deficient, rejected_images=rejected)
    audit['minimum_teacher_images'] = min_teacher_images
    if finalization_policy is not None:
        audit['finalization_policy'] = finalization_policy
        audit['image_root'] = finalization_policy['image_root']
        audit['image_validation_performed'] = True
        for row in manifest:
            row['provenance']['finalization_policy_sha256'] = digest(finalization_policy)
    atomic_json(output / 'materialization-report.json', audit)
    if deficient:
        raise ValueError(f'{len(deficient)} prompts fell below {min_teacher_images} decoded images; '
                         'see materialization-report.json. No completed manifest was written.')
    data = output / 'data'
    data.mkdir(parents=True, exist_ok=True)
    # Keep final-test prompts out of the manifest consumed by training/geometry.
    write_jsonl(data / 'comparisons.jsonl', [r for r in manifest if r['split'] != 'finaltest'])
    write_jsonl(data / 'finaltest.jsonl', [r for r in manifest if r['split'] == 'finaltest'])
    splits = {b['prompt_key']: b['split'] for b in banks}
    final_pairs = [dict(p, split=splits[p['prompt_key']])
                   for p in pairs if set(p['uids']) <= selected_uid_map.get(p['prompt_key'], set())]
    write_jsonl(data / 'original-pairs.jsonl', final_pairs)
    audit['preserved_original_pair_records'] = len(final_pairs)
    audit['files'] = {name: file_sha(data / name) for name in
                      ('comparisons.jsonl', 'finaltest.jsonl', 'original-pairs.jsonl')}
    audit['status'] = 'complete'
    atomic_json(output / 'materialization-report.json', audit)
    return data / 'comparisons.jsonl'


@contextmanager
def materialization_lock(output):
    import fcntl
    path = Path(output) / '.materialize.lock'
    with path.open('a') as stream:
        try:
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise ValueError('Another process is materializing this bank') from exc
        try:
            yield
        finally:
            fcntl.flock(stream, fcntl.LOCK_UN)


def materialize(output, max_transfer_gib, *, download_only=False):
    """Fetch selected images and receipts, optionally deferring split finalization."""
    with materialization_lock(output):
        return _materialize(output, max_transfer_gib, download_only=download_only)


def finalize_cached(output, finalized_output, min_teacher_images):
    """Revalidate a fully fetched bank and publish a separate, audited manifest.

    This operation never opens a remote source, changes the original plan or
    shard receipts, or copies image payloads. An explicit minimum is required.
    Manifest image paths remain relative to the original bank's ``data`` root.
    """
    source, destination = Path(output).resolve(), Path(finalized_output).resolve()
    if (source == destination or source.is_relative_to(destination)
            or any(destination.is_relative_to(source / name) for name in ('data', 'image-receipts'))):
        raise ValueError('Use a separate finalized output outside the original image/receipt directories')
    if type(min_teacher_images) is not int or min_teacher_images < 2:
        raise ValueError('Minimum teacher images must be an integer >= 2')
    with materialization_lock(source):
        plan_path = source / 'plan-report.json'
        plan = json.loads(plan_path.read_text())
        required = ('banks-plan.jsonl', 'original-pairs-plan.jsonl', 'source-index.json')
        for name in required:
            if plan.get('files', {}).get(name) != file_sha(source / name):
                raise ValueError(f'Plan file changed: {name}')
        if min_teacher_images > plan['request']['max_teacher_images']:
            raise ValueError('Minimum teacher images exceeds the planned teacher capacity')
        plan_sha = file_sha(plan_path)
        banks = list(read_jsonl(source / 'banks-plan.jsonl'))
        pairs = list(read_jsonl(source / 'original-pairs-plan.jsonl'))
        if (len({bank['prompt_key'] for bank in banks}) != len(banks)
                or len({bank['prompt_id'] for bank in banks}) != len(banks)):
            raise ValueError('Plan must have unique prompt keys and IDs')
        counts = dict(Counter(bank['split'] for bank in banks))
        expected_counts = {split: plan['request'].get(key, 0) for split, key in (
            ('train', 'train_prompts'), ('heldout', 'eval_prompts'), ('finaltest', 'test_prompts'))}
        expected_counts = {key: value for key, value in expected_counts.items() if value}
        if counts != expected_counts or counts != plan['counts_by_split']:
            raise ValueError('Plan prompt counts differ from the original request')
        planned = {}
        by_shard = defaultdict(list)
        for bank in banks:
            for item in bank['images']:
                if item['uid'] in planned:
                    raise ValueError('Plan contains repeated image UIDs')
                planned[item['uid']] = item
                by_shard[item['locator']['shard']].append(item)
        if len({Path(shard).stem for shard in by_shard}) != len(by_shard):
            raise ValueError('Plan has ambiguous shard receipt filenames')
        receipts, receipt_hashes = {}, {}
        for i, (shard, selected) in enumerate(sorted(by_shard.items()), 1):
            name = Path(shard).stem + '.json'
            path = source / 'image-receipts' / name
            if not path.exists():
                raise ValueError(f'Cached download is incomplete: missing receipt {name}')
            saved_bytes = path.read_bytes()
            saved = json.loads(saved_bytes)
            if saved.get('plan_sha256') != plan_sha or saved.get('complete') is not True:
                raise ValueError(f'Cached shard is incomplete or belongs to another plan: {name}')
            good = [row['uid'] for row in saved['images']]
            bad = {row['uid'] for row in saved['invalid_images']}
            expected = {item['uid'] for item in selected}
            if len(good) != len(set(good)) or set(good) & bad or set(good) | bad != expected:
                raise ValueError(f'Cached shard receipt UID coverage differs from the plan: {name}')
            for failure in saved['invalid_images']:
                if failure['locator'] != planned[failure['uid']]['locator']:
                    raise ValueError('Cached failure locator differs from the plan')
            for receipt in saved['images']:
                expected_path = 'images/' + hashlib.sha256(receipt['uid'].encode()).hexdigest() + '.jpg'
                if (receipt['path'] != expected_path
                        or not (source / 'data' / receipt['path']).resolve().is_relative_to(source / 'data')):
                    raise ValueError('Cached image path differs from the planned storage location')
                validate_image_receipt(source, receipt, planned[receipt['uid']])
                receipts[receipt['uid']] = receipt
            receipt_hashes[name] = hashlib.sha256(saved_bytes).hexdigest()
            if i % 10 == 0 or i == len(by_shard):
                print('VALIDATE_CACHED_SHARDS', i, len(by_shard), 'images', len(receipts), flush=True)
        # Receipts, byte hashes and decoded pixels are all checked before any
        # new manifest is published. Preserve the original selection identity.
        if file_sha(plan_path) != plan_sha or any(
                file_sha(source / name) != plan['files'][name] for name in required) or any(
                file_sha(source / 'image-receipts' / name) != checksum
                for name, checksum in receipt_hashes.items()):
            raise ValueError('Source plan or receipts changed during cached validation')
        policy = dict(schema_version=1, operation='finalize_cached', source_bank=str(source),
            source_plan_sha256=plan_sha, source_receipts_sha256=digest(receipt_hashes),
            image_root=str(source / 'data'),
            selection_minimum_teacher_images=plan['request']['min_teacher_images'],
            effective_minimum_teacher_images=min_teacher_images,
            counts_by_split=counts, selected_prompts_unchanged=True,
            duplicate_policy='Unchanged: remove cross-prompt pixels and within-prompt duplicates.',
            network_image_reads=0)
        destination.mkdir(parents=True, exist_ok=True)
        with materialization_lock(destination):
            request = destination / 'finalization-request.json'
            if request.exists():
                if json.loads(request.read_text()) != policy:
                    raise ValueError('Cached finalization settings changed; choose a new finalized output')
            elif any(path.name != '.materialize.lock' for path in destination.iterdir()):
                raise ValueError('Finalized output is nonempty without a finalization request')
            else:
                atomic_json(request, policy)
            old_report = source / 'materialization-report.json'
            if old_report.exists():
                snapshot = destination / 'source-materialization-report.json'
                if not snapshot.exists():
                    atomic_json(snapshot, json.loads(old_report.read_text()))
            manifest = finalize_manifest(destination, banks, pairs, receipts, plan_sha,
                                         min_teacher_images, finalization_policy=policy)
            print('CACHED_FINALIZATION', json.dumps(dict(
                minimum_teacher_images=min_teacher_images, counts_by_split=counts,
                manifest=str(manifest), image_root=str(source / 'data')), sort_keys=True), flush=True)
            return manifest


def _materialize(output, max_transfer_gib, *, download_only=False):
    import pyarrow.parquet as pq
    output = Path(output)
    if not max_transfer_gib > 0:
        raise ValueError('An explicit positive --max-transfer-gib is required')
    report = json.loads((output / 'plan-report.json').read_text())
    for filename, checksum in report['files'].items():
        if file_sha(output / filename) != checksum:
            raise ValueError(f'Plan file changed: {filename}')
    plan_sha = file_sha(output / 'plan-report.json')
    banks = list(read_jsonl(output / 'banks-plan.jsonl'))
    pairs = list(read_jsonl(output / 'original-pairs-plan.jsonl'))
    items = {item['path']: item for item in source_items(output / 'source-index.json')}
    planned = {item['uid']: item for bank in banks for item in bank['images']}
    prompt_for_uid = {item['uid']: bank['prompt_key'] for bank in banks for item in bank['images']}
    by_shard = defaultdict(list)
    for item in planned.values():
        by_shard[item['locator']['shard']].append(item)
    budget = TransferBudget(output / 'transfer.json', int(max_transfer_gib * 1024 ** 3), plan_sha)
    receipt_dir = output / 'image-receipts'
    receipt_dir.mkdir(exist_ok=True)
    receipts, invalid = {}, []
    for shard_number, (shard, selected) in enumerate(sorted(by_shard.items()), 1):
        receipt_path = receipt_dir / (Path(shard).stem + '.json')
        saved = json.loads(receipt_path.read_text()) if receipt_path.exists() else None
        if saved:
            if saved['plan_sha256'] != plan_sha:
                raise ValueError('Shard receipt belongs to another plan')
            expected_uids = {item['uid'] for item in selected}
            saved_uids = [r['uid'] for r in saved['images']]
            failed_uids = {r['uid'] for r in saved['invalid_images']}
            if (len(set(saved_uids)) != len(saved_uids)
                    or not (set(saved_uids) | failed_uids) <= expected_uids
                    or (saved['complete'] and (set(saved_uids) | failed_uids) != expected_uids)):
                raise ValueError('Shard receipt UID coverage is inconsistent with the plan')
            for receipt in saved['images']:
                validate_image_receipt(output, receipt, planned[receipt['uid']])
                receipts[receipt['uid']] = receipt
            invalid.extend(saved['invalid_images'])
            if saved['complete']:
                continue
        completed = {r['uid'] for r in (saved['images'] if saved else [])}
        shard_receipts = [receipts[uid] for uid in completed]
        shard_invalid = saved['invalid_images'] if saved else []
        pending = [item for item in selected if item['uid'] not in completed]
        with RangeFile(items[shard], budget) as stream:
            parquet = pq.ParquetFile(stream, pre_buffer=False)
            start = 0
            for group_number in range(parquet.num_row_groups):
                row_count = parquet.metadata.row_group(group_number).num_rows
                group_items = [item for item in pending if start <= item['locator']['row'] < start + row_count]
                for side in sorted({item['locator']['side'] for item in group_items}):
                    column = f'jpg_{side}'
                    # Only the selected image side for this row group is projected.
                    table = parquet.read_row_group(group_number, columns=[column,
                        f'image_{side}_uid', f'model_{side}', 'caption'], use_threads=False)
                    for item in (item for item in group_items if item['locator']['side'] == side):
                        offset = item['locator']['row'] - start
                        if (table[f'image_{side}_uid'][offset].as_py() != item['uid']
                                or table[f'model_{side}'][offset].as_py() != item['generator']
                                or normalized(table['caption'][offset].as_py()) != prompt_for_uid[item['uid']]):
                            raise ValueError('Remote source metadata differs from the planned UID/model/prompt')
                        try:
                            payload = table[column][offset].as_py()
                            receipt = store_image(output, item, payload)
                            receipts[item['uid']] = receipt
                            shard_receipts.append(receipt)
                        except (OSError, ValueError, TypeError) as exc:
                            failure = dict(uid=item['uid'], locator=item['locator'], error=type(exc).__name__ + ': ' + str(exc))
                            invalid.append(failure)
                            shard_invalid.append(failure)
                    del table
                    atomic_json(receipt_path, dict(plan_sha256=plan_sha, complete=False,
                                                   images=shard_receipts, invalid_images=shard_invalid))
                start += row_count
            if any(item['locator']['row'] >= start for item in pending):
                raise ValueError('Planned source row exceeds source shard size')
        atomic_json(receipt_path, dict(plan_sha256=plan_sha, complete=True,
                                      images=shard_receipts, invalid_images=shard_invalid))
        print('MATERIALIZE_SHARDS', shard_number, len(by_shard), 'images', len(receipts),
              'reserved_gib', round(budget.used / 1024 ** 3, 3), flush=True)
    atomic_json(output / 'invalid-images.json', invalid)
    if download_only:
        return receipt_dir
    return finalize_manifest(output, banks, pairs, receipts, plan_sha,
                             report['request']['min_teacher_images'])


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    index = sub.add_parser('index', help='Discover and validate all shards of the pinned public dataset')
    index.add_argument('--output', type=Path, required=True)
    metadata = sub.add_parser('metadata', help='Download only eight metadata columns into a local cache')
    metadata.add_argument('--metadata-cache', required=True)
    metadata.add_argument('--source-index', required=True)
    metadata.add_argument('--max-transfer-gib', type=float, default=1.0)
    plan = sub.add_parser('plan', help='Select prompt/image IDs without downloading image payloads')
    plan.add_argument('--output', required=True)
    plan.add_argument('--metadata-cache', required=True)
    plan.add_argument('--source-index', required=True)
    plan.add_argument('--exclude-manifest', dest='exclude_manifests', action='append', default=[])
    for flag, default in (('train-prompts', 5000), ('eval-prompts', 500), ('test-prompts', 0),
                          ('min-teacher-images', 16), ('max-teacher-images', 32), ('seed', 329)):
        plan.add_argument('--' + flag, type=int, default=default)
    fetch = sub.add_parser('materialize', help='Fetch selected image columns on storage/compute host, resumably')
    fetch.add_argument('--output', required=True)
    fetch.add_argument('--max-transfer-gib', type=float, required=True)
    fetch.add_argument('--download-only', action='store_true',
                       help='Write all image receipts for a separate finalize-cached pass')
    cached = sub.add_parser('finalize-cached', help='Revalidate completed local downloads with an explicit minimum; no image downloads')
    cached.add_argument('--output', required=True, help='Original bank directory; its plan and receipts remain unchanged')
    cached.add_argument('--finalized-output', required=True, help='Separate directory for the finalized manifest and policy')
    cached.add_argument('--min-teacher-images', type=int, required=True)
    args = vars(parser.parse_args(argv))
    command = args.pop('command')
    if command == 'index':
        print('SOURCE_INDEX', fetch_source_index(args['output']))
    elif command == 'metadata':
        items = source_items(args['source_index'])
        cache = Path(args['metadata_cache'])
        cache.mkdir(parents=True, exist_ok=True)
        budget = TransferBudget(cache / 'metadata-transfer.json', int(args['max_transfer_gib'] * 1024 ** 3), digest(items))
        download_metadata(cache, items, budget)
        print('METADATA_COMPLETE', len(items))
    elif command == 'plan':
        print('PLAN', create_plan(args.pop('output'), args.pop('metadata_cache'), args.pop('source_index'), **args))
    elif command == 'finalize-cached':
        print('MANIFEST', finalize_cached(**args))
    else:
        print('IMAGE_RECEIPTS' if args['download_only'] else 'MANIFEST', materialize(**args))


if __name__ == '__main__':
    main()
