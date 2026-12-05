"""Audit Rae's custom test set against the unchanged cloud data manifests."""
from collections import defaultdict
import gzip
import hashlib
import json
from pathlib import Path
import unicodedata

ROOT = Path('/opt/siglip-attention')
MANIFESTS = {
    '18k': (ROOT/'overnight-data/manifest.jsonl', 'ac833b05eb3c2fa1399d544120979ada68dda6800b453b9e15c320fabdd7681c'),
    '60k': (ROOT/'large-attention-v1/data/manifest.jsonl', '498f0fe9a890a66cb218421474b20bb34c0a6a91303a99bf8eaad80a5b5d355b'),
    '360k': (Path('/mnt/pickapic360k/run/data/manifest.jsonl'), 'e83906145b67a801e5f1b76532c92f3baebca376c301138026d090ef543e4e42'),
}


def norm(value):
    return ' '.join(unicodedata.normalize('NFKC', value).split()).casefold()


with gzip.open('rae-test.jsonl.gz','rt') as stream:
    cases = list(map(json.loads, stream))
assert len(cases) == 10006
lookup = {kind: defaultdict(set) for kind in ('prompt', 'uid', 'pair')}
for i, case in enumerate(cases):
    a, b = case['uid_a'], case['uid_b']
    lookup['prompt'][norm(case['prompt'])].add(i)
    lookup['uid'][a].add(i)
    lookup['uid'][b].add(i)
    lookup['pair'][tuple(sorted((a,b)))].add(i)
samples = set(range(len(cases)))
common_exposure = set()
known_image_uids = set()
modules = {}
for size, (path, expected) in MANIFESTS.items():
    digest = hashlib.sha256()
    hits = {split: {name: set() for name in lookup} for split in ('train','validation','test')}
    counts = defaultdict(int)
    with path.open('rb') as stream:
        for line in stream:
            digest.update(line)
            row=json.loads(line)
            split=row['split']
            a,b=row['uids']
            counts[split] += 1
            hits[split]['prompt'].update(lookup['prompt'].get(norm(row['prompt']), ()))
            hits[split]['uid'].update(lookup['uid'].get(a, ()))
            hits[split]['uid'].update(lookup['uid'].get(b, ()))
            hits[split]['pair'].update(lookup['pair'].get(tuple(sorted((a,b))), ()))
            known_image_uids.update(u for u in (a,b) if u in lookup['uid'])
    assert digest.hexdigest() == expected
    exposed=set()
    info={}
    for split, by_kind in hits.items():
        union=set().union(*by_kind.values())
        if split != 'test':
            exposed.update(union)
        info[split]=dict(cloud_pairs=counts[split], rae_pairs_with_overlap=len(union),
                         **{f'rae_pairs_with_shared_{name}':len(indices) for name,indices in by_kind.items()})
    clean = samples-exposed
    common_exposure.update(exposed)
    modules[size]=dict(source_sha256=expected, splits=info, rae_pairs_exposed=len(exposed),
                       rae_pairs_disjoint_by_prompt_and_uid=len(clean),
                       rae_disjoint_prompts=len({cases[i]['prompt_key'] for i in clean}),
                       disjoint_ranking_ids=[cases[i]['ranking_id'] for i in sorted(clean)])
report=dict(rae_test_pairs=len(cases), rae_test_unique_images=len(lookup['uid']), cloud_manifests=modules,
            test_image_uids_seen_in_any_cloud_manifest=len(known_image_uids),
            common_disjoint_pairs=len(samples-common_exposure),
            common_disjoint_prompts=len({cases[i]['prompt_key'] for i in samples-common_exposure}))
Path('audit.json').write_text(json.dumps(report,indent=2)+'\n')
print({size:(info['rae_pairs_exposed'],info['rae_pairs_disjoint_by_prompt_and_uid']) for size,info in modules.items()})
