"""Plot paired four-method results from the refined 64D sweep."""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D


STYLES = {
    'preference': ('Preference OT + penalty', '#136783', 'o'),
    'euclidean': ('Euclidean OT + penalty', '#b45e26', 's'),
    'dpo': ('Diffusion DPO', '#80529c', '^'),
    'mixture': ('Random teacher routing', '#2c8063', 'D'),
}


def dominated(p, candidates):
    return any(q['style'] <= p['style'] and q['reward_pct'] >= p['reward_pct']
               and (q['style'] < p['style'] or q['reward_pct'] > p['reward_pct']) for q in candidates)


def build(root, seeds, dpo_steps=400):
    groups = defaultdict(dict)
    for seed in seeds:
        record = json.loads((root / f'seed{seed}/summary.json').read_text())
        assert (record['seed'],record['dim'],record['true_rank'],record['updates']) == (seed,64,8,400)
        assert record.get('dpo_steps', 400) == dpo_steps
        assert len(record['rows']) == 27
        for r in record['rows']:
            key = (r['method'],r.get('penalty'),r.get('beta'),r.get('lr'),r.get('teacher_probability'))
            assert seed not in groups[key]
            groups[key][seed] = (r['normalized_preservation_error'],100*r['teacher_gap_closed'])
    pts = []
    for key, values in groups.items():
        assert set(values) == set(seeds)
        style,reward = zip(*values.values())
        updates = {'dpo': dpo_steps, 'mixture': 0}.get(key[0], 400)
        pts.append(dict(method=key[0],updates=updates,penalty=key[1],beta=key[2],lr=key[3],teacher_probability=key[4],
                        seeds=','.join(map(str,seeds)),style=mean(style),reward_pct=mean(reward),
                        seed_sd_style=stdev(style),seed_sd_reward_pct=stdev(reward)))
    assert len(pts) == 27
    learned = [p for p in pts if p['method'] != 'mixture']
    for p in pts:
        p['frontier'] = not dominated(p,pts)
        p['trained_frontier'] = p['method'] != 'mixture' and not dominated(p,learned)
    return pts


def plot(root, seeds, dpo_steps=400):
    pts = build(root, seeds, dpo_steps)
    path = root / ('frontier-seeds-' + '-'.join(map(str,[seeds[0],seeds[-1]])))
    with path.with_suffix('.csv').open('w',newline='') as f:
        writer = csv.DictWriter(f,fieldnames=list(pts[0]))
        writer.writeheader()
        writer.writerows(sorted(pts,key=lambda p:p['style']))
    fig, axes = plt.subplots(1,2,figsize=(12.3,5.8))
    fig.subplots_adjust(top=.736,bottom=.20,left=.067,right=.98,wspace=.25)
    fig.suptitle('Reward transfer and style preservation in 64 dimensions',x=.066,y=.986,
                 ha='left',fontsize=18,fontweight='bold')
    fig.text(.067,.894,f'Seeds {seeds[0]}–{seeds[-1]}  ·  OT 400 updates  ·  DPO {dpo_steps:,} updates  ·  128 held-out prompts per seed',fontsize=11)
    for i,ax in enumerate(axes):
        ax.spines[['right','top']].set_visible(False)
        ax.grid(alpha=.15)
        front = sorted((p for p in pts if p['frontier'] and (i == 0 or p['style'] > 0)),key=lambda p:p['style'])
        ax.plot([p['style'] for p in front],[p['reward_pct'] for p in front],color='#405260',ls='--',lw=1.3,zorder=2)
        for p in sorted(pts,key=lambda p:p['frontier']):
            label,color,marker=STYLES[p['method']]
            ax.scatter(p['style'],p['reward_pct'],s=48,marker=marker,edgecolor=color,
                       facecolor=color if p['frontier'] else 'white',linewidth=1.4,zorder=3)
        ax.set_ylabel('Teacher reward gap closed (%)')
        ax.set_xlabel('Normalized style error (lower is better)')
    axes[0].set_title('All tested settings',loc='left',fontsize=12,fontweight='bold')
    axes[0].set(xlim=(-.035,1.04),ylim=(-4,105))
    if dpo_steps != 400:
        max_style = max(p['style'] for p in pts)
        max_reward = max(p['reward_pct'] for p in pts)
        axes[0].set_xscale('symlog', linthresh=.004)
        axes[0].set_xlim(-.0006, max_style * 1.3)
        axes[0].set_ylim(-4, max_reward * 1.06)
        ticks = [v for v in [0,.002,.01,.1,1,10,100] if v <= max_style*1.3]
        axes[0].set_xticks(ticks, [f'{v:g}' for v in ticks])
        axes[0].set_xlabel('Normalized style error (linear near zero, then log)')
    axes[1].set_title('Detail at low style error',loc='left',fontsize=12,fontweight='bold')
    axes[1].set(xscale='log',xlim=(.001,.46),ylim=(-1,35),xlabel='Normalized style error (log scale, lower is better)')
    axes[1].set_xticks([.001,.003,.01,.03,.1,.3],['.001','.003','.01','.03','.1','.3'])
    handles=[Line2D([],[],color=c,marker=m,ls='',label=l) for l,c,m in STYLES.values()]
    fig.legend(handles=handles,loc='upper left',bbox_to_anchor=(.06,.87),ncol=4,frameon=False)
    fig.text(.067,.065,'Filled markers lie on the observed Pareto frontier. Random routing calls the teacher with probability p and otherwise uses the original student.',fontsize=9)
    fig.savefig(path.with_suffix('.png'),dpi=160)
    plt.close(fig)


if __name__ == '__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('directory',type=Path)
    parser.add_argument('--dpo-steps', type=int, choices=[400,4000], default=400)
    parser.add_argument('--seed-counts', type=int, nargs='+', choices=[3,4,5], default=[4,5])
    args=parser.parse_args()
    for n in args.seed_counts:
        plot(args.directory, list(range(n)), args.dpo_steps)
