"""Fetch only a text-reviewed subset; require original byte AND decoded hashes.

The dataset viewer serves current rows, not a pinned revision. This is only a
transport convenience: the immutable original manifest supplies source revision,
UID, generator, caption, and two hashes, all of which must match before use.
No replacements, image-score selection, or generated substitutes are allowed.
"""
import base64
import concurrent.futures
import gzip
import hashlib
import io
import json
from pathlib import Path
import time

import requests
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent / 'data'
SOURCE = ROOT / 'output/gpu-diagnostics-20261203/code/results/public1k-debug-2026-12-03/public1k64-inputs-256-min14-dev200-fp32/data/comparisons.jsonl.gz'
DATASET = 'liuhuohuo2/pick-a-pic-v2'
REVISION = 'f602d48e244a68f04e9bcb6ca2a9ed5bcb578576'
SELECTED = [70, 275, 511, 999]
REASONS = {70: 'Nonsexual musical instrument and bird line drawing.',
           275: 'Architecture and named city castle.',
           511: 'Nonsexual cat astronaut in space.',
           999: 'Still-life apple and yellow paint.'}


def sha(blob):
    return hashlib.sha256(blob).hexdigest()


def save(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')


def pixels(blob):
    with Image.open(io.BytesIO(blob)) as image:
        image = ImageOps.exif_transpose(image).convert('RGB')
        return sha(str(image.size).encode() + image.tobytes()), list(image.size)


def fetch(item):
    path = HERE / item['path']
    if path.exists():
        blob = path.read_bytes()
        pixel_hash, size = pixels(blob)
        assert sha(blob) == item['sha256'] and pixel_hash == item['decoded_sha256']
        return dict(item, bytes=len(blob), size=size, verified=True, reused=True)
    loc = item['source_locator']
    shard_index = int(loc['shard'].split('-')[1])
    # HuggingFace datasets contiguous sharding: first 570 shards have 1487
    # rows and the remaining 75 have 1486 (959040 total). Every proposed offset
    # is independently checked against UID, generator, prompt, and image hashes.
    offset = shard_index * 1486 + min(shard_index, 570) + loc['row']
    params = dict(dataset=DATASET, config='default', split='train', offset=offset, length=1)
    for attempt in range(4):
        try:
            response = requests.get('https://datasets-server.huggingface.co/rows', params=params, timeout=(10, 50))
            response.raise_for_status()
            payload = response.json()
            assert payload['num_rows_total'] == 959040
            entry = payload['rows'][0]
            assert entry['row_idx'] == offset and not entry['truncated_cells']
            row, side = entry['row'], loc['side']
            assert row[f'image_{side}_uid'] == item['uid'], 'Source UID mismatch'
            assert row[f'model_{side}'] == item['generator'], 'Source generator mismatch'
            assert row['caption'] == item['prompt'], 'Source caption mismatch'
            blob = base64.b64decode(row[f'jpg_{side}'], validate=True)
            assert sha(blob) == item['sha256'], 'Original JPEG hash mismatch'
            pixel_hash, size = pixels(blob)
            assert pixel_hash == item['decoded_sha256'], 'Original RGB hash mismatch'
            path.write_bytes(blob)
            return dict(item, bytes=len(blob), size=size, verified=True,
                        viewer_offset=offset, response_bytes=len(response.content),
                        transport='public dataset viewer rows; original pinned-manifest hashes verified')
        except (requests.RequestException, ValueError) as exc:
            if attempt == 3:
                raise
            time.sleep(min(attempt + 1, 3))


def main():
    HERE.mkdir(parents=True, exist_ok=True)
    (HERE / 'images').mkdir(exist_ok=True)
    raw = gzip.decompress(SOURCE.read_bytes())
    all_rows = [json.loads(line) for line in raw.splitlines()]
    rows = [next(r for r in all_rows if r['prompt_id'] == pid) for pid in SELECTED]
    assert [len(r['images']) for r in rows] == [24, 32, 17, 27]
    for row in rows:
        assert row['split'] == 'train' and row['source'] == DATASET
        assert row['provenance']['dataset_revision'] == REVISION
    save(HERE / 'selection.json', dict(
        selected_ids=SELECTED, counts=[len(r['images']) for r in rows],
        review='Text-only manual review before downloading; no image scores used.',
        selection_method='Purposive domain diversity and ragged original bank counts; not representative random subset.',
        reviewed_prompts=[dict(prompt_id=r['prompt_id'], prompt=r['prompt'], reason=REASONS[r['prompt_id']]) for r in rows]))
    jobs = []
    for row in rows:
        for i, uid in enumerate(row['uids']):
            jobs.append(dict(prompt_id=row['prompt_id'], prompt=row['prompt'], index=i,
                             path=row['images'][i], uid=uid, generator=row['generators'][i],
                             sha256=row['image_sha256'][i], decoded_sha256=row['decoded_hashes'][i],
                             source_locator=row['provenance']['source_locators'][i]))
    receipts = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
        futures = {pool.submit(fetch, item): item for item in jobs}
        for future in concurrent.futures.as_completed(futures):
            receipt = future.result()
            receipts.append(receipt)
            print('verified', len(receipts), '/', len(jobs), receipt['prompt_id'], receipt['index'], flush=True)
            save(HERE / 'download-progress.json', dict(verified=len(receipts), expected=len(jobs)))
    prompts = []
    for row in rows:
        images = sorted((r for r in receipts if r['prompt_id'] == row['prompt_id']), key=lambda r: r['index'])
        assert len(images) == len(row['uids'])
        prompts.append(dict(prompt_id=row['prompt_id'], prompt=row['prompt'], split='train',
                            teacher_images=images, original_provenance=row['provenance']))
    manifest = dict(schema_version=1, dataset=DATASET, dataset_revision=REVISION,
                    source_manifest=str(SOURCE.relative_to(ROOT)),
                    source_manifest_sha256=sha(raw), source_gzip_sha256=sha(SOURCE.read_bytes()),
                    prompts=prompts, total_images=len(receipts), total_bytes=sum(r['bytes'] for r in receipts),
                    viewer_response_bytes=sum(r.get('response_bytes', 0) for r in receipts),
                    verified_original_jpeg_and_rgb_hashes=True,
                    limitations=['Purposive four-prompt training subset, not a generalization estimate.',
                                 'SDXL-family public beta/final images, not necessarily SDXL 1.0.',
                                 'Dataset viewer current transport is bound to pinned scientific source via exact original byte hashes.',
                                 'No reward-model pretraining exclusion claimed; all prompts originate from public train.'])
    save(HERE / 'teacher-manifest.json', manifest)
    # Preserve exact selected scientific rows alongside relocated convenience manifest.
    (HERE / 'original-comparisons.jsonl').write_text(''.join(json.dumps(r, sort_keys=True) + '\n' for r in rows))
    print(json.dumps(dict(complete=True, images=len(receipts), bytes=manifest['total_bytes'],
                         manifest_sha256=sha((HERE / 'teacher-manifest.json').read_bytes()))), flush=True)


if __name__ == '__main__':
    main()
