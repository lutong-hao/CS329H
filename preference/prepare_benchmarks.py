"""Materialize released test groups without filtering labels or difficult examples."""
import hashlib
import io
import json
import tarfile
import unicodedata
import zipfile
from pathlib import Path

import pyarrow.parquet as pq
from PIL import Image, ImageOps


def normalized(text):
    return ' '.join(unicodedata.normalize('NFKC', text).split())


def sha(blob):
    return hashlib.sha256(blob).hexdigest()


def main():
    root = Path.cwd()
    assert (root / 'downloads-complete').exists()
    cases, image_info = [], {}

    def put(dataset, name, blob):
        path = Path('images') / dataset / name
        if str(path) in image_info:
            assert sha(blob) == image_info[str(path)]['sha256']
            return str(path)
        with Image.open(io.BytesIO(blob)) as im:
            rgb = ImageOps.exif_transpose(im).convert('RGB')
            pixel_hash = sha(str(rgb.size).encode() + rgb.tobytes())
            size = list(rgb.size)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(blob)
        image_info[str(path)] = dict(sha256=sha(blob), pixel_hash=pixel_hash, size=size)
        return str(path)

    for split in ('validation', 'test'):
        shard, = (root / 'downloads').glob(f'{split}_unique-*.parquet')
        rows = pq.read_table(shard).to_pylist()
        assert len(rows) == 500
        assert len({r['caption'] for r in rows}) == 500
        for i, r in enumerate(rows):
            # Released v1 encodes human ties as has_label=False and [.5, .5].
            # The official evaluation retains these rows.
            assert r['label_0'] in (0, .5, 1)
            assert r['has_label'] or r['label_0'] == .5
            assert r['label_0'] + r['label_1'] == 1
            images = [put('pickapic', sha(r[f'jpg_{j}']) + '.jpg', r[f'jpg_{j}']) for j in (0, 1)]
            cases.append(dict(dataset='pickapic', split=split, id=str(r['ranking_id']),
                              prompt=r['caption'], images=images, label_0=r['label_0'],
                              uids=[r[f'image_{j}_uid'] for j in (0, 1)]))

    ir = json.loads((root / 'ir-test.json').read_text())
    assert len(ir) == 466
    needed = {Path(p).name for row in ir for p in row['generations']}
    found = {}
    for filename in ('test_1.zip', 'test_2.zip'):
        with zipfile.ZipFile(root / 'downloads' / filename) as archive:
            for member in archive.infolist():
                name = Path(member.filename).name
                if name in needed:
                    assert name not in found
                    found[name] = put('imagereward', name, archive.read(member))
    assert set(found) == needed, f'Missing ImageReward images: {needed-set(found)}'
    metadata = pq.read_table(root / 'downloads/metadata-test.parquet').to_pylist()
    by_name = {Path(r['image_path']).name: r for r in metadata}
    for row in ir:
        for path, rank in zip(row['generations'], row['ranking']):
            r = by_name[Path(path).name]
            assert r['rank'] == rank and r['prompt_id'] == row['id']
            assert normalized(r['prompt']) == normalized(row['prompt'])
        cases.append(dict(dataset='imagereward', split='test', id=row['id'], prompt=row['prompt'],
                          images=[found[Path(p).name] for p in row['generations']], ranking=row['ranking']))
    assert sum(sum(a != b for i, a in enumerate(r['ranking']) for b in r['ranking'][i+1:]) for r in ir) == 6399

    hpd = json.loads((root / 'hps-test.json').read_text())
    assert len(hpd) == 400
    needed = {Path(p).name for row in hpd for p in row['image_path']}
    found = {}
    with tarfile.open(root / 'downloads/test.tar.gz') as archive:
        for member in archive:
            name = Path(member.name).name
            if member.isfile() and name in needed:
                assert name not in found
                found[name] = put('hpdv2', name, archive.extractfile(member).read())
    assert set(found) == needed
    for i, row in enumerate(hpd):
        assert sorted(row['rank']) == list(range(len(row['rank'])))
        cases.append(dict(dataset='hpdv2', split='test', id=str(i), prompt=row['prompt'],
                          images=[found[Path(p).name] for p in row['image_path']], ranking=row['rank'],
                          raw_rankings=[a['annotation'] for a in row['raw_annotations']]))

    training = [json.loads(s) for s in (root.parent / 'overnight-data/manifest.jsonl').read_text().splitlines()]
    seen = {}
    for split in ('train', 'validation'):
        rows = [r for r in training if r['split'] == split]
        seen[split] = dict(prompts={normalized(r['prompt']).casefold() for r in rows},
                           pixels={im for r in rows for im in r['images']},
                           uids={uid for r in rows for uid in r['uids']})
    overlap = {}
    for case in cases:
        case['model_prompt'] = normalized(case['prompt'])
        case['overlap'] = []
        for split, sets in seen.items():
            if case['model_prompt'].casefold() in sets['prompts']:
                case['overlap'].append(split + '/prompt')
            if any(image_info[p]['pixel_hash'] in sets['pixels'] for p in case['images']):
                case['overlap'].append(split + '/pixels')
            if set(case.get('uids', [])) & sets['uids']:
                case['overlap'].append(split + '/uid')
        key = case['dataset'] + '/' + case['split']
        stats = overlap.setdefault(key, dict(cases=0, images=0, overlapping_cases=0, reasons={}))
        stats['cases'] += 1
        stats['images'] += len(case['images'])
        stats['overlapping_cases'] += bool(case['overlap'])
        for reason in case['overlap']:
            stats['reasons'][reason] = stats['reasons'].get(reason, 0) + 1
    (root / 'cases.json').write_text(json.dumps(cases, indent=2) + '\n')
    (root / 'image-info.json').write_text(json.dumps(image_info, indent=2) + '\n')
    (root / 'overlap-audit.json').write_text(json.dumps(overlap, indent=2) + '\n')
    (root / 'data-complete').touch()
    print('BENCHMARK_DATA_READY', json.dumps(overlap), flush=True)


if __name__ == '__main__':
    main()
