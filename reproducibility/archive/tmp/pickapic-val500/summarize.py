from pathlib import Path
import hashlib
import json
import sys

import numpy as np
import pyarrow.parquet as pq

root = Path.cwd()
rae_root = root / 'output/preference/pickapic-validation-all500'


def read_predictions(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


shard = Path(sys.argv[1])
preflight = "--preflight" in sys.argv
with shard.open('rb') as f:
    shard_hash = hashlib.file_digest(f, 'sha256').hexdigest()
cloud = json.loads((root / 'archived-cloud-report.json').read_text())
assert cloud['sha256'] == shard_hash
metadata = pq.read_table(shard, columns=['ranking_id','has_label','label_0','label_1','are_different']).to_pylist()
assert len(metadata) == len({row['ranking_id'] for row in metadata}) == 500
assert all(row['label_0'] in (0, .5, 1) and row['label_0'] + row['label_1'] == 1 for row in metadata)
assert all(row['has_label'] == (row['label_0'] != .5) for row in metadata)
reference = [(row['ranking_id'], row['label_0'], row['are_different']) for row in metadata]
labels = np.array([value for _, value, _ in reference])
distinct = np.array([value for _, _, value in reference])
primary = (labels != .5) & distinct
assert int(primary.sum()) == 318
sources = {
    'frozen': root / 'archived-frozen-predictions.jsonl',
    'lora': root / 'archived-lora-predictions.jsonl',
    'rae': rae_root / 'rae-predictions.jsonl',
    'pickscore': root / 'pickscore-predictions.jsonl',
}
rae = json.loads((rae_root / 'rae-provenance.json').read_text())
pickscore = None
if preflight:
    del sources['pickscore']
else:
    pickscore = json.loads((root / 'pickscore-provenance.json').read_text())
    assert pickscore['shard_sha256'] == shard_hash
    assert pickscore['checkpoint_sha256'] == 'ef31ef6fc5ff4d9bb90dd232df4e145887ba62c5a03aa2841415f8c25f18d52e'
assert rae['shard_sha256'] == shard_hash and rae['device'] == 'cpu'
models, outcomes = {}, {}
for group, path in sources.items():
    rows = read_predictions(path)
    assert [(row['ranking_id'], row['label'], row['are_different']) for row in rows] == reference
    names = set(rows[0]['margins'])
    assert all(set(row['margins']) == names for row in rows)
    for name in sorted(names):
        margins = np.array([row['margins'][name] for row in rows])
        assert np.isfinite(margins).all() and name not in models
        answers = np.where(margins == 0, .5, margins > 0)
        credit = np.where(answers == labels, 1., np.where((labels == .5) | (answers == .5), .5, 0.))
        record = dict(group=group, full_pairs=len(labels), full_tie_aware_agreement=float(credit.mean()),
                      decisive_distinct_pairs=int(primary.sum()), decisive_distinct_agreement=float(credit[primary].mean()),
                      decisive_distinct_correct=int((credit[primary] == 1).sum()),
                      decisive_distinct_model_ties=int((answers[primary] == .5).sum()),
                      exactly_tied_predictions=int((answers == .5).sum()))
        if group in ('frozen','lora'):
            cached = cloud['models'][name]
            assert abs(record['full_tie_aware_agreement'] - cached['full']['tie_aware_accuracy']) < 1e-12
            assert abs(record['decisive_distinct_agreement'] - cached['full']['decisive_distinct_accuracy']) < 1e-12
            for key in ('overlapping_pairs','training_overlap_pairs','selection_overlap_pairs','checkpoint','sha256','head_parameters'):
                if key in cached:
                    record[key] = cached[key]
        elif group == 'rae':
            record.update(rae['models'][name])
        else:
            record.update(pickscore)
        models[name] = record
        outcomes[name] = credit
assert len(models) == (16 if preflight else 17)
raw_overlap = {name: rec['overlapping_pairs'] for name, rec in models.items() if 'overlapping_pairs' in rec}
report = dict(dataset=cloud['dataset'], revision=cloud['revision'], split=cloud['split'], shard_sha256=shard_hash,
              rows=len(labels), decisive_distinct=int(primary.sum()), rows_without_a_decisive_label=int((labels == .5).sum()),
              flagged_non_distinct=int((~distinct).sum()),
              intersection_tie_and_non_distinct=int(((labels == .5) & ~distinct).sum()),
              metric='Exact label matches receive one, exactly one tie receives a half, and opposite preferences receive zero. Model ties use exact zero margin.',
              execution='All model predictions produced on Google Compute Engine; the archived frozen and LoRA predictions were previously scored on this exact shard.',
              precision_provenance={'rae': {key: rae[key] for key in ('device','precision','calibration_pairs','calibrated_max_errors','near_tie_cutoffs','refined_pairs') if key in rae},
                                    'pickscore': pickscore},
              cloud_overlap=raw_overlap, cloud_overlap_definition=cloud['training_overlap'],
              cloud_common_clean=cloud['common_clean_pairs'],
              cloud_common_clean_decisive=next(iter(cloud['models'].values()))['common_clean']['decisive_distinct_pairs'],
              models=models)
if not preflight:
    (root / 'report.json').write_text(json.dumps(report,indent=2)+'\n')
for name,row in sorted(models.items(), key=lambda item: -item[1]['decisive_distinct_agreement']):
    print(f'{name:58s} {row["full_tie_aware_agreement"]:6.2%}   {row["decisive_distinct_correct"]:3d}/318   {row["decisive_distinct_agreement"]:6.2%}')
