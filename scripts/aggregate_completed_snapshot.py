"""Deduplicate saved measurements and export only paired four-seed endpoints."""
import argparse
from collections import defaultdict, Counter
import csv
import json
from statistics import mean, stdev
from pathlib import Path

p = argparse.ArgumentParser()
p.add_argument('snapshot', type=Path)
a = p.parse_args()
snapshot = json.loads(a.snapshot.read_text())
groups = defaultdict(dict)
for r in snapshot['metrics']:
    spec = {k: float(v) if type(v) in (int, float) else v for k, v in r['spec'].items()}
    key = (json.dumps(spec, sort_keys=True), r['step'])
    if r['seed'] in groups[key]:
        assert groups[key][r['seed']]['test'] == r['test'], key
    groups[key][r['seed']] = r
rows, incomplete = [], []
for (key, step), seeds in sorted(groups.items()):
    s = json.loads(key)
    if set(seeds) != {0, 1, 2, 3}:
        incomplete.append(dict(spec=s, step=step, seeds=sorted(seeds)))
        continue
    xs = [seeds[i]['test']['normalized_preservation_error'] for i in range(4)]
    ys = [100 * seeds[i]['test']['teacher_gap_closed'] for i in range(4)]
    rows.append(dict(method=s['method'], lr=s.get('lr'), step=step,
                     parameter=s.get('lambda', s.get('beta', s.get('probability'))),
                     style_error=mean(xs), reward_pct=mean(ys),
                     style_sd=stdev(xs), reward_pct_sd=stdev(ys), n_seeds=4))
out = a.snapshot.parent
(out / 'paired-means.json').write_text(json.dumps(rows, indent=2))
(out / 'incomplete-settings.json').write_text(json.dumps(incomplete, indent=2))
with (out / 'paired-means.csv').open('w', newline='') as f:
    writer = csv.DictWriter(f, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
print('Snapshot:', snapshot['utc'])
print('Completed groups:', len(rows), dict(Counter((r['method'], r['step']) for r in rows)))
print('Incomplete:', incomplete)
