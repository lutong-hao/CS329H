"""Verify the matched control and export the exploratory larger-lambda sweep."""
import csv
import argparse
import json
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser()
parser.add_argument('--directory', default='results/efficiency_high_lambda')
parser.add_argument('--family', choices=['preference', 'euclidean', 'both'], default='preference')
args = parser.parse_args()
out = ROOT / args.directory
rows, checks = [], []
for seed in range(3):
    new = json.loads((out / f'seed{seed}/summary.json').read_text())
    old_root = ROOT / f'results/efficiency/seed{seed}'
    old = json.loads((old_root / 'summary.json').read_text())
    assert new['status'] == 'complete'
    assert new['frozen_hashes'] == old['frozen_hashes']
    data = json.loads((out / f'seed{seed}/data.json').read_text())
    previous_data = json.loads((old_root / 'data.json').read_text())
    for key in ['max_training_bank_sha256', 'max_validation_bank_sha256', 'reward_hash']:
        assert data[key] == previous_data[key], (seed, key)
    for family in (['preference', 'euclidean'] if args.family == 'both' else [args.family]):
        control = next(r for r in old['results'] if r['teacher_samples'] == 256
                       and r['family'] == family and r['lambda'] == 10 and r['step'] == 400)
        repeat = next(r for r in new['results'] if r['lambda'] == 10 and r['family'] == family)
        differences = {k: abs(repeat['metrics'][k] - control['metrics'][k]) for k in
                       ['normalized_preservation_error', 'teacher_gap_closed', 'normalized_teacher_error']}
        assert max(differences.values()) < 1e-7, (seed, differences)
        checks.append({'seed': seed, 'family': family, 'control_absolute_differences': differences,
                       'frozen_models_and_teacher_banks_match': True})
    for r in new['results']:
        rows.append({**{k: r[k] for k in ['seed', 'teacher_samples', 'family', 'lambda', 'step']},
                     **{k: r['metrics'][k] for k in ['normalized_preservation_error',
                         'teacher_gap_closed', 'normalized_teacher_error', 'independent_preservation_error']}})
with (out / 'metrics.csv').open('w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
summary = []
for family, penalty in sorted({(r['family'], r['lambda']) for r in rows}):
    group = [r for r in rows if r['lambda'] == penalty and r['family'] == family]
    assert len(group) == 3
    record = {'family': family, 'lambda': penalty, 'n': len(group)}
    for key in ['normalized_preservation_error', 'teacher_gap_closed', 'normalized_teacher_error']:
        record[key + '_mean'] = statistics.mean(r[key] for r in group)
        record[key + '_sd'] = statistics.stdev(r[key] for r in group)
    summary.append(record)
result = {'control_checks': checks, 'summary': summary,
          'interpretation': 'Exploratory follow-up, three paired seeds, 400 updates; all candidates reported.'}
(out / 'summary.json').write_text(json.dumps(result, indent=2) + '\n')
print(json.dumps(result, indent=2))
