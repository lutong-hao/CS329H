"""Plot completed four-seed settings from a read-only live metric snapshot."""
import argparse
import csv
from collections import defaultdict
from datetime import datetime
import json
from pathlib import Path
from statistics import mean, stdev
from zoneinfo import ZoneInfo

import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt

SERIES = [
    ('preference', .0003, 'Preference OT', '#136783', 'o'),
    ('euclidean', .0003, 'Euclidean OT + shared penalty', '#b45e26', 's'),
    ('dpo', .0001, 'DPO · LR 0.0001', '#af78c1', '^'),
    ('dpo', .0003, 'DPO · LR 0.0003', '#6b2f90', '^'),
    ('sft', .0003, 'Teacher SFT', '#c24369', 'P'),
    ('routing', None, 'Teacher routing', '#2c8063', 'D'),
    ('euclidean_full', .0003, 'Euclidean OT + full penalty', '#de9a2b', 'v'),
    ('projected_isotropic', .0003, 'Isotropic projected OT', '#458d92', 'h'),
    ('reward_full', .0003, 'Reward + full penalty', '#363b45', 'X'),
]


def main(source):
    out = source.parent
    snapshot = json.loads(source.read_text())
    controls = out / 'higher-lambda-controls.json'
    if controls.exists():
        snapshot['metrics'] += json.loads(controls.read_text())
    groups = defaultdict(dict)
    for r in snapshot['metrics']:
        key = (json.dumps(r['spec'], sort_keys=True), r['step'])
        assert r['seed'] not in groups[key]
        groups[key][r['seed']] = r
    records, incomplete = [], []
    for (spec, step), seeds in sorted(groups.items()):
        if set(seeds) != {0, 1, 2, 3}:
            incomplete.append(dict(spec=json.loads(spec), step=step, seeds=sorted(seeds)))
            continue
        s = json.loads(spec)
        xs = [seeds[i]['test']['normalized_preservation_error'] for i in range(4)]
        ys = [100 * seeds[i]['test']['teacher_gap_closed'] for i in range(4)]
        records.append(dict(method=s['method'], lr=s.get('lr'), step=step,
                            parameter=s.get('lambda', s.get('beta', s.get('probability'))),
                            style_error=mean(xs), reward_pct=mean(ys),
                            style_sd=stdev(xs), reward_pct_sd=stdev(ys), n_seeds=4))
    assert records
    (out / 'paired-means.json').write_text(json.dumps(records, indent=2))
    (out / 'incomplete-settings.json').write_text(json.dumps(incomplete, indent=2))
    with (out / 'paired-means.csv').open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(records[0]))
        w.writeheader()
        w.writerows(records)
    stamp = datetime.fromisoformat(snapshot['utc'].replace('Z', '+00:00')).astimezone(ZoneInfo('America/Los_Angeles'))
    for mode in ['lines', 'points']:
        fig, axes = plt.subplots(1, 2, figsize=(15, 7.6))
        fig.subplots_adjust(top=.72, bottom=.20, left=.07, right=.98, wspace=.22)
        fig.suptitle('Updated reward–style comparison · 64 dimensions', x=.07, y=.975,
                     ha='left', fontsize=20, fontweight='bold')
        fig.text(.07, .915, 'OT/SFT: LR 0.0003, 400 updates · DPO: 4,000 updates · means across seeds 0–3', fontsize=12)
        for method, lr, label, color, marker in SERIES:
            rr = [r for r in records if r['method'] == method and r['lr'] == lr]
            if not rr:
                continue
            rr.sort(key=lambda r: r['parameter'] or 0, reverse=method != 'routing')
            xs, ys = [r['style_error'] for r in rr], [r['reward_pct'] for r in rr]
            for ax in axes:
                if mode == 'lines' and len(rr) > 1:
                    ax.plot(xs, ys, color=color, lw=2.1, label=label)
                else:
                    ax.scatter(xs, ys, color=color, marker=marker, s=39,
                               edgecolors='white', linewidths=.35, label=label, zorder=3)
        handles, labels = axes[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc='upper left', bbox_to_anchor=(.062, .871),
                   frameon=False, ncol=3, fontsize=10, handlelength=3)
        xmax = max(r['style_error'] for r in records) * 1.2
        ymax = max(105, max(r['reward_pct'] for r in records) * 1.1)
        ymin = min(-3, min(r['reward_pct'] for r in records) - 2)
        for i, ax in enumerate(axes):
            ax.set_xscale('symlog', linthresh=.003)
            ax.set(xlim=(-.0002, xmax) if not i else (.005, .6), ylim=(ymin, ymax),
                   xlabel='Normalized style error (lower is better)', ylabel='Teacher reward gap closed (%)')
            if i:
                ax.set_xscale('log')
                ax.set_xticks([.01, .03, .1, .3], ['.01', '.03', '.1', '.3'])
            else:
                ticks = [x for x in [0, .003, .01, .1, 1, 10, 100] if x <= xmax]
                ax.set_xticks(ticks, [f'{x:g}' for x in ticks])
            ax.grid(alpha=.15)
            ax.spines[['top', 'right']].set_visible(False)
            ax.set_title('Full range' if not i else 'Detail at low style error', loc='left', fontweight='bold')
        description = ('Lines connect tested parameters; no smoothing. SFT has one setting and appears as a point.'
                       if mode == 'lines' else 'Each point is one parameter setting averaged across four seeds; partial-seed settings are excluded.')
        fig.text(.07, .115, description, fontsize=10)
        fig.text(.07, .075, f'Snapshot: {stamp:%b %d, %I:%M %p} Pacific. Sweep in progress; added-baseline results are not yet available.', fontsize=10)
        fig.text(.07, .04, 'Existing OT λ = 3, 10, 30 controls are retained. Style error: student = 0, teacher = 1. Routing calls the teacher at inference.', fontsize=9)
        for ext in ['png', 'pdf']:
            fig.savefig(out / f'updated-curves-{mode}.{ext}', dpi=170)
        plt.close(fig)
    print(f'Plotted {len(records)} complete four-seed settings; excluded {len(incomplete)} incomplete settings.')


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('snapshot', type=Path)
    main(p.parse_args().snapshot)
