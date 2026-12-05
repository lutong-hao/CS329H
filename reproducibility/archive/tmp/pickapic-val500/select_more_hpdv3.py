import hashlib
import json
from pathlib import Path
import random
import unicodedata

root = Path('output/preference')
archive = root / 'hpdv3-geometry'
prior = root / 'hpdv3-unseen-100'
output = root / 'hpdv3-unseen-additional'

def rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]

def prompt_key(prompt):
    return ' '.join(unicodedata.normalize('NFKC', prompt).split()).casefold()

prior_rows = rows(prior / 'manifest.jsonl')
prior_protocol = json.loads((prior / 'selection.json').read_text())
seen_prompts = {prompt_key(row['caption']) for row in prior_rows}
seen_prompts.update(prompt_key(row['caption']) for row in rows(root / 'shared-judge-holdout/manifest.jsonl'))
seen_hashes = {row[f'image_{side}_sha256'] for row in prior_rows for side in 'ab'}
seen_ids = {row['ranking_id'] for row in prior_rows}
sources = dict(prior_protocol['generators'],
               infinity={'date': '2024-12-05', 'reference': 'https://arxiv.org/abs/2412.04431'},
               pixart={'date': '2024-03-07', 'reference': 'https://arxiv.org/abs/2403.04692'})
meta = (archive / 'test.json').read_bytes()
assert hashlib.sha256(meta).hexdigest() == prior_protocol['test_metadata_sha256']
test = json.loads(meta)
hashes = json.loads((archive / 'image-sha256.json').read_text())
anchors = rows(archive / 'anchors.jsonl')
matches = []
seed = 3291207
randomizer = random.Random(seed)
for preferred, other in zip(anchors[::2], anchors[1::2]):
    key = preferred['pair_id']
    assert key == other['pair_id'] and preferred['preferred'] and not other['preferred']
    assert preferred['prompt'] == other['prompt']
    prompt = prompt_key(preferred['prompt'])
    if key in seen_ids or prompt in seen_prompts:
        continue
    i = int(key.rsplit('-', 1)[-1])
    official = test[i]
    pair = (preferred, other)
    if not all(anchor['generator'] in sources for anchor in pair):
        continue
    checksums = tuple(hashes[anchor['image']] for anchor in pair)
    if seen_hashes.intersection(checksums) or len(set(checksums)) != 2:
        continue
    for j, anchor in enumerate(pair, 1):
        assert official[f'path{j}'] == anchor['image'] and official[f'model{j}'] == anchor['generator']
        assert official['prompt'] == anchor['prompt']
    a, b = (1, 0) if randomizer.getrandbits(1) else (0, 1)
    matches.append(dict(ranking_id=key, source_row=i, caption=official['prompt'],
                        path_a=pair[a]['image'], path_b=pair[b]['image'],
                        generator_a=pair[a]['generator'], generator_b=pair[b]['generator'],
                        image_a_sha256=checksums[a], image_b_sha256=checksums[b], label=float(a == 0)))
    seen_prompts.add(prompt)
    seen_hashes.update(checksums)
    seen_ids.add(key)
assert len(matches) == len({r['ranking_id'] for r in matches})
assert len({r[f'path_{side}'] for r in matches for side in 'ab'}) == 2 * len(matches)
manifest = ''.join(json.dumps(row, ensure_ascii=False) + '\n' for row in sorted(matches, key=lambda row: row['source_row']))
(output / 'manifest.jsonl').write_text(manifest, encoding='utf-8')
protocol = dict(dataset=prior_protocol['dataset'], revision=prior_protocol['revision'], split=prior_protocol['split'],
                test_metadata_sha256=prior_protocol['test_metadata_sha256'], generators=sources,
                pickscore_reference=prior_protocol['pickscore_checkpoint_history'],
                generator_provenance='https://openaccess.thecvf.com/content/ICCV2025/supplemental/Ma_HPSv3_Towards_Wide-Spectrum_ICCV_2025_supplemental.pdf#page=2',
                rows=len(matches), image_count=2*len(matches),
                selection='All remaining eligible archived pairs, excluding previous pilot and 800-pair holdout by normalized prompt, and additional pilot duplicates by image byte hash. Both generators must postdate PickScore v1.',
                seed_for_ab_order=seed, manifest_sha256=hashlib.sha256(manifest.encode()).hexdigest(),
                previous_pilot_manifest_sha256=prior_protocol['manifest_sha256'],
                label_definition='1 if image A is human preferred, 0 if image B is human preferred')
(output / 'selection.json').write_text(json.dumps(protocol, indent=2) + '\n')
checks = sorted((row[f'image_{side}_sha256'], row[f'path_{side}']) for row in matches for side in 'ab')
Path('tmp/pickapic-val500/hpd-image-checksums.txt').write_text(''.join(f'{digest}  {path}\n' for digest, path in checks))
print(len(matches), 'additional pairs,', len(checks), 'images')
