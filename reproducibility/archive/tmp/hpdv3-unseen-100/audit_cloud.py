from collections import defaultdict
from pathlib import Path
import hashlib
import json

from prepare_holdout import ARCHIVES, decoded_jpeg, normal

rows = [json.loads(line) for line in Path('holdout/manifest.jsonl').read_text().splitlines()]
prompts = {normal(row['caption']): row['ranking_id'] for row in rows}
pixels = {}
uids = {}
for row in rows:
    for side in ('a', 'b'):
        image = Path(row[f'path_{side}'])
        pixels[decoded_jpeg(image.read_bytes())[1]] = image.stem
        uids[image.stem] = image.stem
assert len(pixels) == 100
checks = {}
for name, (path, expected) in ARCHIVES.items():
    split_counts = defaultdict(int)
    matches = defaultdict(lambda: dict(prompt=set(), uid=set(), decoded_rgb=set()))
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for line in stream:
            digest.update(line)
            entry = json.loads(line)
            split = entry['split']
            split_counts[split] += 1
            key = normal(entry['prompt'])
            if key in prompts:
                matches[split]['prompt'].add(prompts[key])
            matches[split]['uid'].update(uids[key] for key in entry['uids'] if key in uids)
            matches[split]['decoded_rgb'].update(pixels[key] for key in entry['images'] if key in pixels)
    assert digest.hexdigest() == expected
    checks[name] = dict(source_sha256=expected, splits={
        split: dict(rows=count, **{kind: sorted(items) for kind, items in matches[split].items()})
        for split, count in split_counts.items()})
Path('cloud-overlap.json').write_text(json.dumps(checks, indent=2) + '\n')
print({name: {split: {kind: len(values) for kind, values in rec.items() if kind != 'rows'} for split, rec in details['splits'].items()} for name, details in checks.items()})
