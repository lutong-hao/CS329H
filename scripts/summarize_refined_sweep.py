"""Summarize complete five-world pairs and plot their measured reward/style tradeoffs."""
import argparse
import json
from pathlib import Path
from statistics import mean, stdev

from matplotlib import pyplot as plt


def summarize(root):
    seeds = list(range(5))
    rows = {}
    ranks = {}
    for s in seeds:
        state = json.loads((root / f'seed{s}' / 'summary.json').read_text())
        inputs = state['inputs']
        assert inputs['seed'] == s and inputs['updates'] == 400 and state['status'] == 'complete'
        ranks[s] = inputs['rank']
        for r in state['rows']:
            sample = rows.setdefault((r['method'], r['lambda']), {})
            assert s not in sample
            sample[s] = dict(reward_pct=100 * r['metrics']['teacher_gap_closed'],
                             style_error=r['metrics']['normalized_preservation_error'])
    assert len(rows) == 12 and all(set(v) == set(seeds) for v in rows.values())
    summary = []
    for (method, weight), sample in sorted(rows.items()):
        avg = {k: mean(r[k] for r in sample.values()) for k in sample[0]}
        spread = {k: stdev(r[k] for r in sample.values()) for k in sample[0]}
        summary.append(dict(method=method, penalty=weight, mean=avg, seed_sd=spread, per_seed=sample))
    for r in summary:
        p = r['mean']
        r['on_pooled_frontier'] = not any(
            a['mean']['reward_pct'] >= p['reward_pct'] and a['mean']['style_error'] <= p['style_error']
            and a['mean'] != p for a in summary)
    (root / 'comparison.json').write_text(json.dumps(dict(selected_ranks=ranks, results=summary), indent=2)+'\n')
    fig, ax = plt.subplots(figsize=(8, 5), layout='constrained')
    for method, label, color, marker in [('preference','Preference OT + penalty','#15568b','o'),
                                        ('euclidean','Euclidean OT + penalty','#a64a1f','s')]:
        rr = [r for r in summary if r['method'] == method]
        ax.plot([i['mean']['style_error'] for i in rr], [i['mean']['reward_pct'] for i in rr],
                color=color, marker=marker, lw=1.4, label=label)
        for r in rr:
            ax.annotate(f"{r['penalty']:g}", (r['mean']['style_error'], r['mean']['reward_pct']),
                        xytext=(4, 5), textcoords='offset points', fontsize=8, color=color)
    ax.set_xscale('log')
    ax.set_xlabel('Normalized style error (lower is better, log scale)')
    ax.set_ylabel('Teacher reward gap closed (%)')
    ax.set_title('64D distillation after 400 updates · five-seed means')
    ax.grid(alpha=.16)
    ax.legend()
    ax.margins(x=.14, y=.14)
    fig.savefig(root / 'reward_style.png', dpi=160)
    plt.close(fig)
    for r in summary:
        print(r['method'], r['penalty'], r['mean'], r['seed_sd'], r['on_pooled_frontier'])


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('directory', nargs='?', type=Path, default=Path('results/refined_sweep'))
    summarize(p.parse_args().directory)
