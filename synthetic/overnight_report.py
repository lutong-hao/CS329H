"""Validation-only cutoff selection and paired, descriptive test means."""
import csv
import itertools
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev

from .run import save_json


def summarize(out, plan, stage):
    groups = defaultdict(list)
    validation_rows = defaultdict(list)
    test_rows = {}
    for path in sorted(out.glob('seed*/*/step*/metrics.json')):
        with path.open() as f:
            r = json.load(f)
        key = (r['seed'],path.parent.parent.name,r['step'])
        test_rows[key] = r['test']
        validation_rows[r['seed'],r['spec']['method']].append((key,r['validation']))
        groups[path.parent.parent.name,r['step']].append(r)
    selections = []
    budgets = sorted(set(plan['sft_steps'] + plan['dpo_steps']))
    for (seed,method), rows in validation_rows.items():
        for cap,budget in itertools.product(plan['validation_style_caps'],budgets):
            valid = [(k,v) for k,v in rows if k[2]<=budget and v['preservation_error']<=cap]
            key = min(valid,key=lambda t:(-t[1]['learned_utility'],t[1]['preservation_error'],t[0][2],t[0][1]))[0] if valid else None
            selections.append(dict(seed=seed,method=method,update_budget=budget,validation_style_cap=cap,selection=key))
    save_json(out/'validation-selections.json',dict(stage=stage,selections=selections))
    scored = [dict(**r,test=test_rows[tuple(r['selection'])] if r['selection'] else None) for r in selections]
    save_json(out/'selected-test-results.json',dict(stage=stage,rows=scored))
    dest = out/'paired-means.csv'
    with dest.with_suffix('.tmp').open('w',newline='') as f:
        w = csv.writer(f)
        w.writerow(['condition','step','seeds','reward_gap_pct','reward_gap_pct_seed_sd','style_error','style_error_seed_sd','mean_training_seconds'])
        for (name,step),rows in sorted(groups.items()):
            if {r['seed'] for r in rows} != set(plan['seeds']):
                continue
            rewards = [100*r['test']['teacher_gap_closed'] for r in rows]
            styles = [r['test']['normalized_preservation_error'] for r in rows]
            w.writerow([name,step,len(rows),mean(rewards),stdev(rewards),mean(styles),stdev(styles),mean(r['train_seconds'] for r in rows)])
    dest.with_suffix('.tmp').replace(dest)
