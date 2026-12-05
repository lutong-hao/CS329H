"""Materialize the ranked random sample with parallel downloads and pixel audits.

Independent shard receipts make retries deterministic. This creates a separate
360k/6k/2k dataset; it never writes the parent manifest, checkpoints, or caches.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import gzip
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import tempfile

from plan_random_expansion import REPO, REV, PARENT_SHA, write_json


def materialize_shard(job):
    import pyarrow.parquet as pq
    from PIL import Image
    from prepare import COLS, decoded_id, digest
    shard, candidates, out, heldout_pixels, old_pairs, parent_images = job
    out = Path(out)
    identity = digest(json.dumps([r['source_row'] for r in candidates]).encode())[:20]
    receipt = out / 'receipts' / (Path(shard).stem + '-' + identity + '.json')
    if receipt.exists():
        return json.loads(receipt.read_text())
    wanted = {r['source_row']: r for r in candidates}
    accepted = []
    rejected = 0
    with tempfile.NamedTemporaryFile(dir=out/'scratch', suffix='.parquet') as tmp:
        subprocess.run(['curl', '-fLsS', '--retry', '5', '--retry-all-errors', '--max-time', '900',
                        '-o', tmp.name, f'https://huggingface.co/datasets/{REPO}/resolve/{REV}/{shard}'], check=True)
        offset = 0
        for batch in pq.ParquetFile(tmp.name).iter_batches(batch_size=16, columns=COLS, use_threads=False):
            for raw in batch.to_pylist():
                index = offset
                offset += 1
                if index not in wanted:
                    continue
                row = wanted[index]
                assert [raw['image_0_uid'], raw['image_1_uid']] == row['uids']
                assert raw['has_label'] and raw['label_0'] == row['label'] and raw['label_1'] == 1-row['label']
                blobs = [raw['jpg_0'], raw['jpg_1']]
                try:
                    hashes = [decoded_id(b) for b in blobs]
                except (OSError, ValueError, TypeError, Image.DecompressionBombError):
                    rejected += 1
                    continue
                pair = digest('|'.join(sorted(hashes)).encode())
                if hashes[0] == hashes[1] or set(hashes) & heldout_pixels or pair in old_pairs:
                    rejected += 1
                    continue
                for key, blob in zip(hashes, blobs):
                    dest = out / 'images' / (key + '.jpg')
                    if not dest.exists():
                        old = Path(parent_images) / (key + '.jpg')
                        if old.exists():
                            try:
                                dest.symlink_to(old.resolve())
                            except FileExistsError:
                                pass
                        else:
                            # Unique temp names prevent collisions between parallel shards.
                            with tempfile.NamedTemporaryFile(dir=dest.parent, suffix='.tmp', delete=False) as f:
                                f.write(blob)
                                stage = Path(f.name)
                            stage.replace(dest)
                accepted.append(dict(row, images=hashes, pair_id=pair, split='train'))
    result = dict(rows=accepted, rejected=rejected, source_shard=shard)
    write_json(receipt, result)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--plan', type=Path, required=True)
    p.add_argument('--parent', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--workers', type=int, default=12)
    a = p.parse_args()
    report = json.loads((a.plan/'report.json').read_text())
    assert report['status'] == 'candidate_plan_ready'
    target = report['additional_comparisons']
    raw = (a.parent/'manifest.jsonl').read_bytes()
    assert hashlib.sha256(raw).hexdigest() == PARENT_SHA
    parent = [json.loads(l) for l in raw.splitlines()]
    if (a.out/'audit.json').exists():
        audit = json.loads((a.out/'audit.json').read_text())
        assert audit['parent_manifest'] == PARENT_SHA and audit['additional_comparisons'] == target
        assert hashlib.sha256((a.out/'manifest.jsonl').read_bytes()).hexdigest() == audit['manifest']
        return
    for folder in ['images', 'scratch', 'receipts']:
        (a.out/folder).mkdir(parents=True, exist_ok=True)
    config = dict(parent_manifest=PARENT_SHA, plan_config=json.loads((a.plan/'config.json').read_text()))
    if (a.out/'config.json').exists():
        assert json.loads((a.out/'config.json').read_text()) == config
    else:
        write_json(a.out/'config.json', config)
    heldout_pixels = {im for r in parent if r['split'] != 'train' for im in r['images']}
    old_pairs = {r['pair_id'] for r in parent}
    with gzip.open(a.plan/'ranked-candidates.jsonl.gz', 'rt') as f:
        ranked = [json.loads(l) for l in f]
    accepted = []
    seen = set(old_pairs)
    offset = 0
    while len(accepted) < target:
        needed = target - len(accepted)
        wave = ranked[offset:offset+needed]
        if not wave:
            raise RuntimeError('Eligible candidates exhausted after pixel audit')
        offset += len(wave)
        by_shard = {}
        for row in wave:
            by_shard.setdefault(row['shard'], []).append(row)
        # Scratch and source-image headroom; feature allocation is a separate step.
        if shutil.disk_usage(a.out).free < 30*2**30:
            raise RuntimeError('At least 30 GiB free required before materialization')
        jobs = [(s, rows, str(a.out), heldout_pixels, old_pairs, str(a.parent/'images')) for s, rows in sorted(by_shard.items())]
        wave_rows = []
        with ProcessPoolExecutor(max_workers=a.workers) as pool:
            for i, result in enumerate(pool.map(materialize_shard, jobs), 1):
                wave_rows.extend(result['rows'])
                write_json(a.out/'progress.json', dict(phase='materialize', shards_done=i, shards_total=len(jobs),
                           previous_accepted=len(accepted), wave_valid_rows=len(wave_rows), target=target))
        for row in sorted(wave_rows, key=lambda r: (r['random_priority'], r['uid_pair'])):
            if row['pair_id'] in seen:
                continue
            seen.add(row['pair_id'])
            accepted.append(row)
    assert len(accepted) == target
    for r in parent:
        for key in r['images']:
            dest = a.out/'images'/(key+'.jpg')
            if not dest.exists():
                dest.symlink_to((a.parent/'images'/(key+'.jpg')).resolve())
    additions = [{k:v for k,v in r.items() if k not in ['random_priority', 'uid_pair', 'source_row']} for r in accepted]
    final = parent + additions
    for field in ['prompt_key', 'uids', 'images']:
        held = {v for r in parent if r['split'] != 'train' for v in ([r[field]] if field=='prompt_key' else r[field])}
        new = {v for r in additions for v in ([r[field]] if field=='prompt_key' else r[field])}
        assert not held & new, field
    assert len({r['pair_id'] for r in final}) == len(final)
    payload = ''.join(json.dumps(r, sort_keys=True)+'\n' for r in final).encode()
    stage = a.out/'manifest.tmp'; stage.write_bytes(payload); stage.replace(a.out/'manifest.jsonl')
    write_json(a.out/'audit.json', dict(manifest=hashlib.sha256(payload).hexdigest(), parent_manifest=PARENT_SHA,
               additional_comparisons=target, train_pairs=60000+target, validation_pairs=6000, test_pairs=2000,
               parent_rows_unchanged=True, heldout_unchanged=True, pixel_and_uid_and_prompt_disjoint=True,
               selected_candidates_examined=offset, seed=report['seed'], new_unique_images=len({im for r in additions for im in r['images']} - {im for r in parent for im in r['images']})))


if __name__ == '__main__':
    main()
