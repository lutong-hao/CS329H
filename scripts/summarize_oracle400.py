"""Aggregate completed or partial paired geometry replays; never pool different settings."""
import argparse
import csv
import json
from pathlib import Path
from statistics import mean, stdev

def read_pairs(root):
    groups = {}
    for p in sorted(root.glob('oracle*/seed*/paired_so_far.json')):
        result = json.loads(p.read_text())
        assert result['seed'] == int(p.parent.name[4:])
        for v in result['results']:
            key = (result['dim'], v['family'], v['teacher_samples'], v['lambda'], v['step'])
            seed = result['seed']
            group = groups.setdefault(key, {})
            assert seed not in group and v['step'] == 400
            group[seed] = v
    output = []
    for (dim, method, bank, lam, steps), seed_rows in sorted(groups.items()):
        row = dict(dim=dim, family=method, teacher_samples=bank, penalty=lam, updates=steps,
                   seeds=','.join(map(str, sorted(seed_rows))), n=len(seed_rows))
        for metric, short, scale in [
            ('normalized_preservation_error','style',1), ('teacher_gap_closed','reward_pct',100),
            ('normalized_teacher_error','content',1), ('original_other_sw2_squared','raw_style',1),
            ('style_tv_from_original','style_mix_tv',1)]:
            arrays = [[r[k][metric]*scale for r in seed_rows.values()] for k in ('learned','oracle')]
            diffs = [b-a for a,b in zip(*arrays)]
            for k, xs in zip(['learned','oracle','paired_delta'], [*arrays,diffs]):
                row[f'{short}_{k}'] = mean(xs)
            row[f'{short}_paired_sd'] = stdev(diffs) if len(diffs)>1 else None
        output.append(row)
    return output

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('results',type=Path)
    args = parser.parse_args()
    rows = read_pairs(args.results)
    if rows:
        output = args.results/'paired_summary.csv'
        with output.open('w',newline='') as f:
            writer = csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
        print('Wrote',output,'with',len(rows),'settings')
    else: print('No evaluated oracle checkpoints yet.')
