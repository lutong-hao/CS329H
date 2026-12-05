from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def main():
    p = argparse.ArgumentParser()
    p.add_argument('directories', nargs='+')
    p.add_argument('--output', required=True)
    args = p.parse_args()
    runs = []
    configs = []
    for directory in args.directories:
        path = Path(directory)
        runs.append(json.loads((path / 'summary.json').read_text()))
        configs.append(json.loads((path / 'config.json').read_text()))
    # Do not accidentally pool different experiment designs.
    normalized = [{k:v for k,v in c.items() if k not in ['seed', 'device']} for c in configs]
    if any(c != normalized[0] for c in normalized[1:]):
        raise ValueError('Only runs with identical experimental configurations can be aggregated')
    if len(set(c['seed'] for c in configs)) != len(configs):
        raise ValueError('Repeated seeds are not independent replicates')
    metrics = ['true_utility', 'teacher_gap_closed', 'style_tv_from_original',
               'true_complement_drift', 'utility_w2_squared', 'style_distance_to_catalog',
               'content_distance_to_catalog', 'content_variance']
    names = list(runs[0]['metrics'])
    rows = []
    lookup = {}
    for name in names:
        for metric in metrics:
            vals = [r['metrics'][name].get(metric) for r in runs]
            vals = [v for v in vals if v is not None]
            if not vals:
                continue
            row = dict(method=name, metric=metric, n_seeds=len(vals), mean=float(np.mean(vals)),
                       std=float(np.std(vals, ddof=1)) if len(vals)>1 else 0.0,
                       minimum=min(vals), maximum=max(vals))
            rows.append(row)
            lookup[(name,metric)] = row
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    data = {'seeds': [c['seed'] for c in configs], 'runs': args.directories,
            'config_without_seed': normalized[0], 'statistics': rows,
            'interpretation': 'Error bars are standard deviations across independent seeds, not confidence intervals. Exploratory small-scale results.'}
    (out / 'summary.json').write_text(json.dumps(data, indent=2)+'\n')
    with (out / 'metrics.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False})
    fig, axes = plt.subplots(3,2,figsize=(12,11),constrained_layout=True)
    panels = [
        ('teacher_gap_closed', 'Teacher utility gap closed', 'Fraction of gap'),
        ('true_complement_drift', 'Unwanted feature drift', 'Paired squared displacement'),
        ('style_tv_from_original', 'Change in style frequencies', 'Total variation distance'),
        ('utility_w2_squared', 'Mismatch with teacher utility distribution', 'Empirical W2 squared'),
        ('content_distance_to_catalog', 'Content validity: distance to prototypes', 'Mean squared distance'),
        ('style_distance_to_catalog', 'Style validity: distance to prototypes', 'Mean squared distance')]
    trained = [n for n in names if n not in ['original','teacher']]
    colors = ['#6a82cf','#3ba395','#15876f','#b57b9e','#76527e']
    for ax,(metric,title,ylabel) in zip(axes.flat,panels):
        means = [lookup[(n,metric)]['mean'] for n in trained]
        errors = [lookup[(n,metric)]['std'] for n in trained]
        labels = [n.replace('spot_lambda','SPOT λ=').replace('euclidean_lambda','Euclidean λ=') for n in trained]
        ax.bar(labels,means,yerr=errors,capsize=4,color=colors[:len(trained)])
        ax.set_title(title)
        ax.set_ylabel(ylabel)
        ax.tick_params(axis='x',rotation=25)
        ax.axhline(0,color='#999999',lw=.5)
        if metric.endswith('distance_to_catalog'):
            ax.axhline(lookup[('original',metric)]['mean'],color='#556270',ls=':',label='Original student')
            ax.axhline(lookup[('teacher',metric)]['mean'],color='#d08a28',ls='--',label='Teacher')
            ax.legend(fontsize=8)
    fig.suptitle(f'{len(runs)} independent seeds: d={configs[0]["dim"]}, rank={configs[0]["rank"]}, k={configs[0]["k"]}\n'
                 'Held-out contexts; error bars show seed-to-seed standard deviation', fontsize=13)
    fig.savefig(out / 'results.png',dpi=160)
    plt.close(fig)
    print(json.dumps({'output':str(out), 'statistics': rows},indent=2))


if __name__ == '__main__':
    main()
