"""Report the declared efficiency sweep without picking test-winning settings."""
from __future__ import annotations
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from .run import save_json


METRICS = ['normalized_teacher_error','normalized_utility_error','normalized_preservation_error',
           'independent_preservation_error','true_complement_drift','teacher_gap_closed',
           'content_distance_to_catalog','content_variance_ratio_to_teacher','adaptation_seconds']
OBJECTIVES = {'content':'normalized_teacher_error','utility':'normalized_utility_error'}
LABELS = {'preference':'Preference OT + penalty','euclidean':'Euclidean OT + penalty'}
COLORS = {'preference':'#21877d','euclidean':'#a97035'}


def aggregate(rows,keys):
    grouped = {}
    for row in rows:
        grouped.setdefault(tuple(row[key] for key in keys),[]).append(row)
    result = []
    for values,group in grouped.items():
        assert len(group)==3,(values,len(group))
        out = dict(zip(keys,values),n=len(group))
        for metric in METRICS:
            out[metric+'_mean'] = float(np.mean([row[metric] for row in group]))
            out[metric+'_std'] = float(np.std([row[metric] for row in group],ddof=1))
        out['lambdas'] = [row['lambda'] for row in group]
        out['validation_feasible_seeds'] = sum(row.get('validation_feasible',True) for row in group)
        result.append(out)
    return result


def csv_file(path,rows):
    with path.open('w',newline='') as handle:
        writer = csv.DictWriter(handle,fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
        writer.writeheader()
        writer.writerows(rows)


def thresholds(selected,summary,protocol,axis,fixed):
    """First tested budget meeting BOTH targets, not a fitted/interpolated crossing."""
    result = []
    for objective,metric in OBJECTIVES.items():
        for cap in protocol['preservation_caps']:
            for target in protocol['teacher_targets']:
                for family in protocol['families']:
                    candidates = sorted([row for row in summary if row['objective']==objective and
                        row['preservation_cap']==cap and row['family']==family and
                        all(row[k]==v for k,v in fixed.items())],key=lambda row:row[axis])
                    hits = [row for row in candidates if row[metric+'_mean']<=target and
                            row['normalized_preservation_error_mean']<=cap]
                    first = hits[0] if hits else None
                    by_seed = []
                    for seed in protocol['seeds']:
                        points = sorted([row for row in selected if row['seed']==seed and row['objective']==objective
                            and row['preservation_cap']==cap and row['family']==family and
                            all(row[k]==v for k,v in fixed.items())],key=lambda row:row[axis])
                        good = [row[axis] for row in points if row[metric]<=target and row['normalized_preservation_error']<=cap]
                        by_seed.append(min(good) if good else None)
                    successes = None
                    if first is not None:
                        points = [row for row in selected if row['objective']==objective and row['preservation_cap']==cap
                            and row['family']==family and row[axis]==first[axis] and all(row[k]==v for k,v in fixed.items())]
                        successes = sum(row[metric]<=target and row['normalized_preservation_error']<=cap for row in points)
                    result.append({'objective':objective,'preservation_cap':cap,'target':target,'family':family,
                        'axis':axis,**fixed,'minimum_at_mean':first[axis] if first else None,
                        'successful_seeds_at_that_budget':successes,'minimum_by_seed':by_seed})
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--directory',default='results/efficiency')
    args = parser.parse_args()
    root = Path(args.directory)
    protocol = json.loads((root/'seed0/protocol.json').read_text())['protocol']
    runs = [json.loads((root/f'seed{seed}/summary.json').read_text()) for seed in protocol['seeds']]
    raw,selected = [],[]
    for run in runs:
        assert run['status']=='complete'
        index = {}
        for row in run['results']:
            flat = {key:row[key] for key in ['seed','teacher_samples','teacher_outputs','family','lambda','step','adaptation_seconds']}
            flat.update({key:row['metrics'][key] for key in METRICS if key!='adaptation_seconds'})
            flat.update({'validation_'+key:value for key,value in row['validation'].items()})
            index[(row['teacher_samples'],row['family'],row['step'],row['lambda'])] = flat
            raw.append(flat)
        for choice in run['choices']:
            flat = index[(choice['teacher_samples'],choice['family'],choice['step'],choice['lambda'])]
            selected.append({**flat,**{key:choice[key] for key in ['objective','preservation_cap','validation_feasible']}})
    grid_summary = aggregate(raw,['teacher_samples','family','lambda','step'])
    summary = aggregate(selected,['teacher_samples','family','step','objective','preservation_cap'])
    teacher_thresholds = thresholds(selected,summary,protocol,'teacher_samples',{'step':max(protocol['steps'])})
    update_thresholds = [row for n in sorted(set([min(protocol['teacher_samples_per_context']),
                                                max(protocol['teacher_samples_per_context'])]))
                         for row in thresholds(selected,summary,protocol,'step',{'teacher_samples':n})]
    paired = []
    for objective,metric in OBJECTIVES.items():
        for cap in protocol['preservation_caps']:
            for n in protocol['teacher_samples_per_context']:
                deltas = []
                for seed in protocol['seeds']:
                    row = {family:next(r for r in selected if r['objective']==objective and r['preservation_cap']==cap
                        and r['teacher_samples']==n and r['seed']==seed and r['family']==family
                        and r['step']==max(protocol['steps'])) for family in protocol['families']}
                    deltas.append({key:row['preference'][key]-row['euclidean'][key]
                                   for key in [metric,'normalized_preservation_error']})
                paired.append({'objective':objective,'preservation_cap':cap,'teacher_samples':n,
                    'target_error_difference_mean':float(np.mean([r[metric] for r in deltas])),
                    'target_error_difference_std':float(np.std([r[metric] for r in deltas],ddof=1)),
                    'style_error_difference_mean':float(np.mean([r['normalized_preservation_error'] for r in deltas])),
                    'target_error_differences_by_seed':[r[metric] for r in deltas]})
    for name,rows in [('metrics.csv',raw),('grid_summary.csv',grid_summary),('selected.csv',selected),
                      ('selected_summary.csv',summary),('teacher_thresholds.csv',teacher_thresholds),
                      ('update_thresholds.csv',update_thresholds),('paired_differences.csv',paired)]:
        csv_file(root/name,rows)
    saved = {'grid':grid_summary,'selected':summary,'teacher_thresholds':teacher_thresholds,
             'update_thresholds':update_thresholds,'paired_differences':paired,'endpoints':len(raw),
             'trajectories':len(raw)//len(protocol['steps']),
             'peak_rss_mib':max(run['peak_rss_mib'] for run in runs),
             'wall_seconds_sum':sum(run['wall_seconds'] for run in runs)}
    save_json(root/'summary.json',saved)
    make_figures(root,protocol,summary)
    write_report(root,protocol,runs,saved)
    print(root/'RESULTS.md')


def make_figures(root,protocol,summary):
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
    primary_cap = protocol['primary_preservation_cap']
    fig,axes = plt.subplots(2,2,figsize=(11.5,8),constrained_layout=True)
    for i,(objective,metric) in enumerate(OBJECTIVES.items()):
        for family in protocol['families']:
            rows = sorted([row for row in summary if row['family']==family and row['objective']==objective
                           and row['preservation_cap']==primary_cap and row['step']==max(protocol['steps'])],
                           key=lambda row:row['teacher_samples'])
            for ax,key in zip(axes[i],[metric,'normalized_preservation_error']):
                ax.errorbar([row['teacher_samples'] for row in rows],[row[key+'_mean'] for row in rows],
                    yerr=[row[key+'_std'] for row in rows],marker='o',capsize=3,label=LABELS[family],color=COLORS[family])
        axes[i,0].set_title(('Content' if objective=='content' else 'Utility-distribution')+' matching; lower is better')
        axes[i,1].set_title('Preservation for '+objective+'-selected models')
        axes[i,0].axhline(protocol['primary_teacher_target'],color='#999',linestyle=':',label='Error target')
        axes[i,1].axhline(primary_cap,color='#999',linestyle=':',label='Preservation cap')
        for ax in axes[i]:
            ax.set_xscale('log',base=4)
            ax.set_xticks(protocol['teacher_samples_per_context'],[str(n) for n in protocol['teacher_samples_per_context']])
            ax.set_xlabel('Distinct teacher outputs per context (includes geometry anchors)')
            ax.set_ylabel('Normalized squared distribution error')
            ax.grid(alpha=.15)
            ax.legend(fontsize=8)
    fig.suptitle('Teacher-sample efficiency at 1,200 updates\nSame larger reward; validation-selected penalty; mean ± SD across three seeds',fontsize=13)
    fig.savefig(root/'teacher_sample_efficiency.png',dpi=170)
    plt.close(fig)
    fig,axes = plt.subplots(2,2,figsize=(11.5,8),constrained_layout=True)
    for i,(objective,metric) in enumerate(OBJECTIVES.items()):
        for j,n in enumerate([min(protocol['teacher_samples_per_context']),max(protocol['teacher_samples_per_context'])]):
            ax = axes[i,j]
            for family in protocol['families']:
                rows = sorted([row for row in summary if row['family']==family and row['objective']==objective
                    and row['preservation_cap']==primary_cap and row['teacher_samples']==n],key=lambda row:row['step'])
                ax.errorbar([row['step'] for row in rows],[row[metric+'_mean'] for row in rows],
                    yerr=[row[metric+'_std'] for row in rows],marker='o',capsize=3,label=LABELS[family],color=COLORS[family])
                # Open circles identify test preservation failures at the mean.
                bad = [row for row in rows if row['normalized_preservation_error_mean']>primary_cap]
                if bad:
                    ax.scatter([row['step'] for row in bad],[row[metric+'_mean'] for row in bad],
                               s=100,facecolors='none',edgecolors='red',zorder=5)
            ax.axhline(protocol['primary_teacher_target'],color='#999',linestyle=':')
            ax.set_xscale('log')
            ax.set_xticks(protocol['steps'],[str(step) for step in protocol['steps']])
            ax.set_title(f'{objective.capitalize()} matching; {n} teacher outputs/context')
            ax.set_xlabel('Updates per candidate (three penalty candidates)')
            ax.set_ylabel('Normalized squared distribution error')
            ax.grid(alpha=.15)
            ax.legend(fontsize=8)
    fig.suptitle('Learning curves with the same optimizer and student capacity\nRed rings mark mean test preservation above 0.01; error bars are seed SD',fontsize=13)
    fig.savefig(root/'update_efficiency.png',dpi=170)
    plt.close(fig)


def write_report(root,protocol,runs,saved):
    summary = saved['selected']
    cap,target = protocol['primary_preservation_cap'],protocol['primary_teacher_target']
    last = max(protocol['steps'])
    largest = max(protocol['teacher_samples_per_context'])
    def point(objective,family,n,step=last,limit=cap):
        return next(row for row in summary if row['objective']==objective and row['family']==family
            and row['teacher_samples']==n and row['step']==step and row['preservation_cap']==limit)
    def value(row,key,digits=4):
        return f"{row[key+'_mean']:.{digits}f} ± {row[key+'_std']:.{digits}f}"
    def threshold(rows,objective,family,limit=cap,goal=target,n=None):
        return next(row for row in rows if row['objective']==objective and row['family']==family
            and row['preservation_cap']==limit and row['target']==goal
            and (n is None or row.get('teacher_samples')==n))
    def budget(row):
        n = row['minimum_at_mean']
        return 'Not reached' if n is None else f"{n} ({row['successful_seeds_at_that_budget']}/3 seeds succeed there)"
    lines = ['# Sample efficiency with the larger reward', '',
        f"Completed {saved['trajectories']} training trajectories and {saved['endpoints']} checkpoints across three seeds. "
        'Every declared setting is retained. The reward is the width-256 broader-support MLP trained on 200,000 comparisons '
        'in the previous study. It is frozen and shared by both methods. All numbers below are means ± sample SD across seeds, '
        'not confidence intervals. Smoke runs are excluded.', '',
        '## Main question and prespecified readout', '',
        f"The primary question is whether preference-weighted OT reaches normalized teacher-content mismatch ≤ {target:g} "
        f"while keeping normalized style mismatch ≤ {cap:g}, with fewer distinct teacher outputs. "
        'The comparator is Euclidean OT with the SAME learned-complement preservation penalty. This isolates the effect '
        'of the preference-weighted transport cost. Both receive the same pretrained reward, original student, teacher, '
        'optimizer, student capacity, diffusion sampler, data banks and preservation-weight choices.', '']
    for objective in OBJECTIVES:
        a = threshold(saved['teacher_thresholds'],objective,'preference')
        b = threshold(saved['teacher_thresholds'],objective,'euclidean')
        lines += [f"For **{objective} matching**, at {last:,} updates, the first tested teacher budget reaching the target "
            f"at the three-seed mean is **{budget(a)}** outputs/context for preference OT and **{budget(b)}** for Euclidean OT. "
            'These are coarse-grid first hits, not interpolated sample-complexity estimates.', '']
    smallest = min(protocol['teacher_samples_per_context'])
    low = {family:point('content',family,smallest) for family in protocol['families']}
    reduction = 100*(1-low['preference']['normalized_teacher_error_mean']/low['euclidean']['normalized_teacher_error_mean'])
    style_reduction = 100*(1-low['preference']['normalized_preservation_error_mean']/low['euclidean']['normalized_preservation_error_mean'])
    differences = next(row for row in saved['paired_differences'] if row['objective']=='content'
                       and row['preservation_cap']==cap and row['teacher_samples']==smallest)
    wins = sum(delta<0 for delta in differences['target_error_differences_by_seed'])
    lines += [f"At the lowest teacher budget, preference OT reduces mean content error by {reduction:.1f}% "
        f"and mean style error by {style_reduction:.1f}% relative to the comparator. Content improves in {wins}/3 seeds. "
        'This is a low-data performance signal; it does not by itself establish fewer teacher queries to reach a fixed target. '
        'At larger budgets the content curves nearly coincide, with the Euclidean comparator slightly better at the largest bank.', '']
    lines += ['The utility-distribution readout is a declared secondary objective. It asks whether the distribution of '
        'true utility matches the teacher for each context; it does not reward overshooting the teacher’s utility. '
        'Matching this one-dimensional distribution does not establish that the whole content distribution matches. '
        'The primary content metric covers the full true preference subspace. Both require preservation at the same time.', '',
        '## Budget accounting and selection', '',
        'Teacher budgets are 4, 16, 64 and 256 outputs per training/validation context. There are 64 training contexts and '
        '16 validation contexts, so total available teacher outputs are respectively 320, 1,280, 5,120 and 20,480. '
        'Maximal banks are generated once for the experiment; each condition sees only its nested prefix. These are '
        'information budgets, not a measurement of total teacher calls spent running this entire cached sweep. Independent '
        'test references are evaluation only and never enter training or selection.', '',
        'Geometry uses the same budgeted training bank. The initial mixture has 64 original-student anchors per context '
        'and 64 teacher-anchor entries. At budgets below 64, the available teacher points are repeated uniformly to maintain '
        'equal mixture weight; this adds no observations. At budgets above 64, its first 64 points supply teacher anchors. '
        'The global subspace and per-context metric stay fixed, following the original proposal. The adaptation loss and '
        'preservation penalty are unchanged.', '',
        'Each condition trains to 1,200 updates and saves checkpoints at 100, 200, 400, 800 and 1,200. Each update generates '
        '64 student outputs and uses the same-noise original-student reference. Teacher targets are sampled with replacement '
        'from the finite bank. Replaying a cached target is not counted as a new teacher observation.', '',
        'Both methods receive preservation weights 0.1, 1 and 10. For each seed, budget, checkpoint and objective, select '
        'the lowest validation target mismatch among candidates meeting the validation style cap. If none meet it, keep '
        'the candidate with lowest validation style error and mark it infeasible. No seed or failed condition is dropped. '
        'All choices are written to disk before test generator outputs are inspected.', '',
        'Validation uses ONLY the learned reward and learned subspace: content uses sliced W2 in that subspace; utility '
        'uses scalar W2 between learned reward scores; preservation uses sliced W2 in its learned complement. Validation '
        'teacher samples also obey the budget. For unequal sample counts, exact empirical quantile replication compares '
        'the small teacher sample with 256 generated student samples. Ground-truth factors enter test evaluation only.', '',
        'The fixed pretrained reward used 200,000 training comparisons plus 4,096 validation comparisons for checkpoint '
        'selection. Both methods share this same upfront resource. Thus any teacher-sample-efficiency '
        'finding is conditional on that reward already being available. This study is not evidence of fewer human preference '
        'labels or superiority over Diffusion-DPO. Learning curves count updates per candidate; evaluating three penalty '
        'candidates costs three times that number of updates for both methods. Teacher banks are shared across candidates.', '',
        '## Held-out results at the primary preservation cap', '',
        f"Preservation cap {cap:g}; {last:,} updates. Penalties are selected independently per seed using validation. "
        'All errors are normalized squared distribution distances: original student has target mismatch 1 and preservation '
        'mismatch 0; the teacher reference has target mismatch 0 and preservation mismatch 1. Lower is better.', '',
        '| Selection objective | Teacher outputs/context | Method | Target mismatch ↓ | Style mismatch ↓ | Selected penalties by seed |',
        '|---|---:|---|---:|---:|---|']
    for objective,metric in OBJECTIVES.items():
        for n in protocol['teacher_samples_per_context']:
            for family in protocol['families']:
                row = point(objective,family,n)
                lines.append(f"| {objective} | {n} | {LABELS[family]} | {value(row,metric)} | "
                    f"{value(row,'normalized_preservation_error')} | {row['lambdas']} |")
    lines += ['',f"![Teacher sample efficiency]({root.resolve()/'teacher_sample_efficiency.png'})", '',
        '## All declared teacher-data targets', '',
        'Each entry is the smallest TESTED teacher budget per context for which both mean target error and mean preservation '
        'meet their thresholds at 1,200 updates. Counts in parentheses give how many individual seeds meet both thresholds '
        'at that budget. A favorable mean is not success in every seed. “Not reached” is not an infinite sample requirement; '
        'the target was simply not reached within the tested grid. Per-seed first-hit budgets are retained in the CSV.', '',
        '| Objective | Style cap | Target error | Preference OT minimum | Euclidean OT minimum |',
        '|---|---:|---:|---|---|']
    for objective in OBJECTIVES:
        for limit in protocol['preservation_caps']:
            for goal in protocol['teacher_targets']:
                a = threshold(saved['teacher_thresholds'],objective,'preference',limit,goal)
                b = threshold(saved['teacher_thresholds'],objective,'euclidean',limit,goal)
                lines.append(f"| {objective} | {limit:g} | {goal:g} | {budget(a)} | {budget(b)} |")
    lines += ['', '## Update efficiency', '',
        f"At the smallest and largest teacher banks ({smallest} and {largest} outputs/context), these are the first tested checkpoints meeting both "
        'targets. Selection remains validation-only at each checkpoint; the threshold assessment uses the held-out test set. '
        'The low-data curves are a secondary readout. These are optimizer-specific learning curves rather than '
        'convergence-rate claims. First hits need not be permanent: some individual runs deteriorate after crossing a target.', '',
        '| Teacher outputs/context | Objective | Style cap | Target error | Preference OT updates | Euclidean OT updates |',
        '|---:|---|---:|---:|---|---|']
    for n in sorted(set([smallest,largest])):
        for objective in OBJECTIVES:
            for limit in protocol['preservation_caps']:
                for goal in protocol['teacher_targets']:
                    a = threshold(saved['update_thresholds'],objective,'preference',limit,goal,n)
                    b = threshold(saved['update_thresholds'],objective,'euclidean',limit,goal,n)
                    lines.append(f"| {n} | {objective} | {limit:g} | {goal:g} | {budget(a)} | {budget(b)} |")
    lines += ['',f"![Learning curves]({root.resolve()/'update_efficiency.png'})", '',
        '## Paired differences', '',
        'Preference OT minus Euclidean OT, within each seed, using separately validation-selected penalties at the primary '
        'style cap and 1,200 updates. Negative target differences favor preference OT. Preservation must be assessed alongside '
        'target error; a better unconstrained target score is not a win if style preservation fails.', '',
        '| Objective | Teacher outputs/context | Δ target error, mean ± SD | Δ style error, mean | Target differences by seed |',
        '|---|---:|---:|---:|---|']
    for row in saved['paired_differences']:
        if row['preservation_cap']==cap:
            values=', '.join(f'{v:+.4f}' for v in row['target_error_differences_by_seed'])
            lines.append(f"| {row['objective']} | {row['teacher_samples']} | "
                f"{row['target_error_difference_mean']:+.4f} ± {row['target_error_difference_std']:.4f} | "
                f"{row['style_error_difference_mean']:+.5f} | {values} |")
    lines += ['', '## Limits', '',
        'This is a small synthetic study with three seeds. All target/cap combinations were fixed before the sweep, but '
        'the secondary targets are exploratory and should not be treated as independent confirmatory discoveries. '
        'Test-set threshold crossings characterize the declared policies; test metrics never choose their penalty weights. '
        'Raw unselected checkpoints remain available to inspect the tradeoff and failed validation constraints.', '',
        'Low-budget validation references are noisy, and this is part of the limited-teacher-information experiment. '
        'The geometry rank, learning rate, Sinkhorn regularization and diffusion sampler are fixed. The penalty grid is '
        'bounded; no claim is made about all possible tuning of either method. Different loss normalizations and finite '
        'optimization can influence update efficiency. A teacher-data curve at 1,200 updates is not an asymptotic '
        'sample-complexity result.', '',
        'The world still has true utility gradient Ac, independent of the item. Its conditional preference metric is rank '
        'one. Matching a scalar utility distribution leaves other aspects of content underdetermined. Content variance, '
        'prototype distances, independent-reference style error and true-null paired drift are retained in the CSVs to '
        'detect misleading rewards or preservation results. The earlier DPO runs used different preference data budgets '
        'and are not mixed into this comparison.', '',
        f"Peak memory was {saved['peak_rss_mib']:.1f} MiB per process. Summed process runtime was "
        f"{saved['wall_seconds_sum']/60:.1f} minutes, with up to three seeds running concurrently. Existing teacher/student/reward "
        'training is excluded from that runtime. No VM was used. All frozen model hashes and fixed geometries were checked.', '',
        '## Reproduce', '', '```bash',
        'bash scripts/python.sh -m unittest discover -s tests -v',
        'for seed in 0 1 2; do',
        '  bash scripts/python.sh -m synthetic.efficiency --seed "$seed"',
        'done',
        'bash scripts/python.sh -m synthetic.efficiency_report',
        '```', '',
        'Protocol: `configs/efficiency.json`. Training/evaluation: `synthetic/efficiency.py`. '
        'Per-seed `selection.json` records every validation choice; `data.json` records teacher budgets and reward/data hashes. '
        'Raw grid metrics, selected policies, threshold crossings and paired effects are saved as CSV and JSON. '
        'The checkpoint callback is tested to leave the adaptation trajectory unchanged.', '']
    (root/'RESULTS.md').write_text('\n'.join(lines))


if __name__=='__main__':
    main()
