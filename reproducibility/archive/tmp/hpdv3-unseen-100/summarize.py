from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path
import unicodedata

import numpy as np
import pyarrow.parquet as pq

base = Path('output/preference')
root = base / 'hpdv3-unseen-100'
geometry = base / 'hpdv3-geometry'

def load(path):
    return json.loads(path.read_text())

def records(path):
    return [json.loads(line) for line in path.read_text().splitlines()]

def normal(text):
    return ' '.join(unicodedata.normalize('NFKC', text).split()).casefold()

selection = load(root / 'selection.json')
path = root / 'manifest.jsonl'
assert hashlib.sha256(path.read_bytes()).hexdigest() == selection['manifest_sha256']
manifest = records(path)
n = len(manifest)
assert n == selection['rows'] == 50
order = [(row['ranking_id'], row['label']) for row in manifest]
assert len({i for i, _ in order}) == n
labels = np.asarray([label for _, label in order], dtype=bool)
preference = np.where(labels, 1.0, -1.0)
np_rng = np.random.default_rng(3291206)
bootstrap = np_rng.integers(n, size=(20000, n))
models, outcomes, signs = {}, {}, {}
for group in ('pickscore', 'frozen', 'lora', 'rae'):
    rows = records(root / f'{group}-predictions.jsonl')
    report = load(root / f'{group}-report.json')
    assert report['selection'] == selection
    assert [(row['ranking_id'], row['label']) for row in rows] == order
    assert all(set(row['margins']) == set(report['models']) for row in rows)
    for name, summary in report['models'].items():
        values = np.asarray([row['margins'][name] for row in rows])
        assert np.isfinite(values).all()
        assert (((values > 0) == labels).sum(), int((values == 0).sum())) == (summary['correct'], summary['tied_scores'])
        assert name not in outcomes
        signed = values * preference
        agreement = np.where(signed == 0, 0.5, signed > 0)
        outcomes[name] = agreement
        signs[name] = np.sign(signed)
        provenance = {k:v for k,v in summary.items() if k not in ('correct','accuracy','tied_scores','pairs')}
        models[name] = dict(provenance, group=group, correct=int((signed > 0).sum()), pairs=n,
                            accuracy=float(agreement.mean()), tied_scores=int((signed == 0).sum()),
                            bootstrap_interval_95=np.quantile(agreement[bootstrap].mean(axis=1), [.025, .975]).tolist())
assert len(models) == 17
pick_protocol = load(geometry / 'results/pickscore-normalized/protocol.json')
assert models['PickScore v1']['checkpoint_sha256'] == pick_protocol['checkpoint_sha256']
baseline = outcomes['PickScore v1']
for name, agreement in outcomes.items():
    if name == 'PickScore v1':
        continue
    delta = agreement - baseline
    better, worse = int((delta > 0).sum()), int((delta < 0).sum())
    wins_test = min(better, worse)
    comparisons = better + worse
    models[name].update(accuracy_delta_vs_pickscore=float(delta.mean()),
                        paired_bootstrap_interval_95=np.quantile(delta[bootstrap].mean(axis=1), [.025, .975]).tolist(),
                        wins_vs_pickscore=better, losses_vs_pickscore=worse,
                        exact_mcnemar_p=(min(1.0, 2*sum(math.comb(comparisons, k) for k in range(wins_test+1))/2**comparisons)
                                         if comparisons and not (models[name]['tied_scores'] or models['PickScore v1']['tied_scores']) else None))

lookup = {normal(row['caption']): row['ranking_id'] for row in manifest}
uids = {Path(row[f'path_{side}']).stem for row in manifest for side in ('a', 'b')}
rae_splits = defaultdict(lambda: dict(prompt_pairs=set(), uids=set()))
rae_path = base / 'rae-training-set-replay/pairs.parquet'
for entry in pq.read_table(rae_path, columns=['split','prompt_key','uid_a','uid_b']).to_pylist():
    item = rae_splits[entry['split']]
    if entry['prompt_key'] in lookup:
        item['prompt_pairs'].add(lookup[entry['prompt_key']])
    item['uids'].update(uids.intersection((entry['uid_a'], entry['uid_b'])))
rae_audit = {split: {key: sorted(values) for key, values in sets.items()} for split, sets in rae_splits.items()}
cloud_audit = load(root / 'cloud-overlap.json')
anchors = records(geometry / 'anchors.jsonl')
assert all(a['pair_id'] == b['pair_id'] and a['prompt'] == b['prompt'] for a, b in zip(anchors[::2], anchors[1::2]))
anchor_pairs = [row['pair_id'] for row in anchors[::2]]
tokens = {}
for key in ('pickscore','attention'):
    audit = load(geometry / (key + '-prompt-lengths.json'))
    length = audit['hpdv3']['token_counts']
    assert len(length) == len(anchor_pairs)
    lengths_by_id = dict(zip(anchor_pairs, length))
    tokens[key] = dict(limit=audit['limit'], above_limit=sum(lengths_by_id[i] > audit['limit'] for i, _ in order))

pick_archive = load(geometry / 'results/pickscore-normalized/anchor-diagnostics.json')
score_map = {(row['pair_id'],row['image']): row['score'] for row in pick_archive}
previous = np.asarray([score_map[row['ranking_id'],row['path_a']] - score_map[row['ranking_id'],row['path_b']]
                       for row in manifest])
pick_archive_agreement = int((np.sign(previous*preference) == signs['PickScore v1']).sum())
comparisons = {}
for left, right in (
    ('pilot_24k/mlp_medium.pt', '9.93M transformer (360k scratch)'),
    ('9.93M transformer (360k scratch)', '9.93M transformer (60k sweep winner)'),
    ('55.77M transformer (60k)', '55.77M transformer (18k)'),
):
    delta = outcomes[left] - outcomes[right]
    comparisons[left + ' vs. ' + right] = dict(
        accuracy_delta=float(delta.mean()),
        paired_bootstrap_interval_95=np.quantile(delta[bootstrap].mean(axis=1), [.025, .975]).tolist(),
        left_only=int((delta > 0).sum()), right_only=int((delta < 0).sum()),
    )
report = dict(selection=selection, models=models, paired_comparisons=comparisons,
              accuracy_definition='Fraction matching the human preferred image, with half credit for tied model scores',
              uncertainty='Paired bootstrap over the 50 unique prompts; 20,000 resamples; intervals unadjusted',
              sample_prompt_token_limits=tokens, archived_pickscore_predictions_agree=pick_archive_agreement,
              cloud_overlap=cloud_audit, rae_replay_overlap=rae_audit)
stage = root / 'report.tmp'
stage.write_text(json.dumps(report, indent=2) + '\n')
stage.replace(root / 'report.json')
for name, entry in sorted(models.items(), key=lambda item: -item[1]['accuracy']):
    print(f'{name:59s} {entry["correct"]:2d}/{n}  {entry["accuracy"]:5.1%}   ties={entry["tied_scores"]}   delta_ci={entry.get("paired_bootstrap_interval_95")}')
print('Truncation:',tokens, '| Rae replay overlap:',rae_audit,'| PickScore archive agreement:',pick_archive_agreement)
