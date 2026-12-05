"""Combined descriptive report including added baseline ablations."""
import csv
import json
from collections import defaultdict
from statistics import mean, stdev

import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from .supplement_report import spec_key


def report(root, out, plan):
    records = json.loads((out / 'metrics.json').read_text())
    # Retain compatible, already-completed settings between the new grid endpoints.
    for path in sorted((root / 'results').glob('seed*/*/step*/metrics.json')):
        r = json.loads(path.read_text())
        s = r['spec']
        if s['method'] in ('preference', 'euclidean'):
            keep = s['lr'] == plan['lr'] and r['step'] == 400 and 0 <= s['lambda'] <= 1
        elif s['method'] == 'dpo':
            keep = r['step'] == 4000 and any(s['lr'] == family['lr'] and
                    min(family['betas']) <= s['beta'] <= max(family['betas'])
                    for family in plan['dpo_families'])
        else:
            keep = False
        if keep:
            records.append(r)
    unique = {}
    for r in records:
        key = (r['seed'], spec_key(r['spec']), r['step'])
        if key in unique:
            assert unique[key]['test'] == r['test'], key
        unique[key] = r
    groups = defaultdict(list)
    for (_, spec, step), r in unique.items():
        groups[spec, step].append(r)
    means, incomplete = [], []
    for (spec, step), rows in sorted(groups.items()):
        if {r['seed'] for r in rows} != set(plan['seeds']):
            incomplete.append(dict(spec=json.loads(spec), step=step, seeds=[r['seed'] for r in rows]))
            continue
        s = json.loads(spec)
        xs = [r['test']['normalized_preservation_error'] for r in rows]
        ys = [100*r['test']['teacher_gap_closed'] for r in rows]
        means.append(dict(method=s['method'], lr=s.get('lr'), step=step,
                          parameter=s.get('lambda', s.get('beta', s.get('probability'))),
                          style=mean(xs), reward_pct=mean(ys),
                          style_sd=stdev(xs), reward_pct_sd=stdev(ys), seeds=len(rows)))
    (out / 'incomplete-settings.json').write_text(json.dumps(incomplete, indent=2))
    (out / 'paired-means.json').write_text(json.dumps(means, indent=2))
    with (out / 'paired-means.csv').open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(means[0]))
        w.writeheader()
        w.writerows(means)
    series = [('preference', plan['lr'], 'Preference OT', '#136783', 'o'),
              ('euclidean', plan['lr'], 'Euclidean OT', '#b45e26', 's'),
              ('dpo', .0001, 'DPO · LR 0.0001', '#af78c1', '^'),
              ('dpo', .0003, 'DPO · LR 0.0003', '#6b2f90', '^'),
              ('sft', plan['lr'], 'Teacher SFT', '#c24369', 'P'),
              ('routing', None, 'Teacher routing', '#2c8063', 'D'),
              ('euclidean_full', plan['lr'], 'Euclidean OT + full penalty', '#de9a2b', 'v'),
              ('projected_isotropic', plan['lr'], 'Isotropic projected OT', '#458d92', 'h'),
              ('reward_full', plan['lr'], 'Reward + full penalty', '#363b45', 'X')]
    for mode in ['lines', 'points']:
        fig, axes = plt.subplots(1, 2, figsize=(15, 8))
        fig.subplots_adjust(top=.68, bottom=.19, left=.07, right=.98, wspace=.22)
        fig.suptitle('Additional baselines · 64-dimensional reward–style comparison', x=.07, ha='left', fontsize=19)
        fig.text(.07, .90, 'OT/SFT: LR 0.0003, 400 updates · DPO: 4,000 updates · means across seeds 0–3', fontsize=11)
        for method, lr, label, color, marker in series:
            rr = [r for r in means if r['method'] == method and r['lr'] == lr]
            rr.sort(key=lambda r: r['parameter'] or 0, reverse=method != 'routing')
            for ax in axes:
                xs, ys = [r['style'] for r in rr], [r['reward_pct'] for r in rr]
                if mode == 'lines' and len(rr) > 1:
                    ax.plot(xs, ys, color=color, lw=2, label=label)
                else:
                    ax.scatter(xs, ys, color=color, marker=marker, s=38, label=label)
        handles, labels = axes[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc='upper left', bbox_to_anchor=(.062, .855), frameon=False, ncol=3)
        xmax = max(r['style'] for r in means) * 1.2
        ymax = max(105, max(r['reward_pct'] for r in means) * 1.1)
        for i, ax in enumerate(axes):
            ax.set_xscale('symlog', linthresh=.001)
            ax.set(xlim=(-.0002, xmax) if i == 0 else (.005, .6), ylim=(-3, ymax),
                   xlabel='Normalized style error (lower is better)', ylabel='Teacher reward gap closed (%)')
            if i:
                ax.set_xscale('log')
            ax.grid(alpha=.15)
            ax.spines[['top', 'right']].set_visible(False)
            ax.set_title('Full range' if not i else 'Detail at low style error')
        fig.text(.07, .075, 'Measured settings only; no smoothing. Compatible historical settings are retained. SFT has no λ and appears as one point.', fontsize=9)
        for suffix in ['png', 'pdf']:
            fig.savefig(out / f'curves-{mode}.{suffix}', dpi=170)
        plt.close(fig)
