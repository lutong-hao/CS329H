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
    parser = argparse.ArgumentParser()
    parser.add_argument('directory')
    args = parser.parse_args()
    out = Path(args.directory)
    cfg = json.loads((out / 'config.json').read_text())
    summary = json.loads((out / 'summary.json').read_text())
    rows = summary['metrics']
    names = list(rows)
    labels = [n.replace('spot_lambda', 'SPOT λ=').replace('euclidean_lambda', 'Euclidean λ=') for n in names]
    colors = ['#778899', '#d08a28', '#6a82cf', '#3ba395', '#15876f', '#b57b9e', '#76527e'][:len(names)]
    plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False})
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), constrained_layout=True)
    ax = axes[0, 0]
    ax.bar(labels, [rows[n]['true_utility'] for n in names], color=colors)
    ax.set_title('True utility on held-out contexts')
    ax.set_ylabel('Known ground-truth reward')
    ax.tick_params(axis='x', rotation=20)
    ax = axes[0, 1]
    bottom = np.zeros(len(names))
    for j, color in enumerate(['#397ba3', '#da9870', '#9ca757']):
        vals = np.array([rows[n]['style_frequencies'][j] for n in names])
        ax.bar(labels, vals, bottom=bottom, color=color, label='Style ' + str(j+1))
        bottom += vals
    ax.axhline(cfg['student_style'][0], color='black', ls=':', lw=1, label='Original population style-1 rate')
    ax.set_ylim(0, 1)
    ax.tick_params(axis='x', rotation=20)
    ax.set_title('Style frequencies (nearest known style)')
    ax.legend(fontsize=8, loc='lower right')
    ax = axes[1, 0]
    for i, n in enumerate(names):
        if 'true_complement_drift' in rows[n]:
            ax.scatter(rows[n]['true_complement_drift'], rows[n]['true_utility'], color=colors[i], s=65, label=labels[i])
    ax.axhline(rows['teacher']['true_utility'], color=colors[1], ls='--', lw=1)
    ax.set_xlabel('Paired drift in TRUE preference-insensitive directions')
    ax.set_ylabel('True utility')
    ax.set_title('Transfer versus preservation')
    ax.legend(fontsize=8)
    ax = axes[1, 1]
    ev = np.array(summary['geometry']['learned_eigenvalues'])
    ev = np.maximum(ev, 0)
    ax.plot(np.arange(1, len(ev)+1), ev / max(ev.sum(), 1e-12), 'o-', label='Learned H')
    tr = np.zeros(len(ev))
    tr[:cfg['rank']] = summary['geometry']['true_population_eigenvalues']
    ax.plot(np.arange(1, len(ev)+1), tr, 's--', label='True population H')
    ax.axvline(cfg['k']+0.5, color='gray', ls=':', label='Retained k')
    ax.set_xlabel('Eigenvalue index')
    ax.set_ylabel('Fraction of trace')
    ax.set_title('Preference geometry spectrum')
    ax.legend(fontsize=8)
    fig.suptitle(f'Synthetic SPOT: d={cfg["dim"]}, rank={cfg["rank"]}, k={cfg["k"]}, seed={cfg["seed"]}\n'
                 'Conditional diffusion models; learned BT reward; unchanged Sinkhorn + complement penalty', fontsize=13)
    fig.savefig(out / 'results.png', dpi=160)
    plt.close(fig)
    fields = ['method', 'true_utility', 'teacher_gap_closed', 'style_tv_from_original',
              'true_complement_drift', 'utility_w2_squared', 'style_distance_to_catalog',
              'content_distance_to_catalog', 'content_variance']
    with (out / 'metrics.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for name, row in rows.items():
            writer.writerow({'method': name, **{k: row.get(k, '') for k in fields[1:]}})
    print(str(out / 'results.png'))


if __name__ == '__main__':
    main()
