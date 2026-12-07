"""Rebuild the shared validation, synthetic ablations, and paired image-preference tables as CSV."""
import csv
import json
import math
from statistics import mean

from analyze_dpo_style_ablation import bracket


def write_csv(path, rows):
    """Write column headings and rows in display order."""
    with path.open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def judge_table(root):
    """Reconcile published aggregate rows with the underlying metrics available in Git."""
    evidence = root / 'paper/evidence/reward_models'
    with (evidence / 'shared_validation_table.csv').open(newline='') as stream:
        rows = list(csv.DictReader(stream))
    clip = json.loads((evidence / 'clip_validation.json').read_text())
    geometry = json.loads((root / 'analysis/pickscore_geometry/results/geometry.json').read_text())
    for row in rows:
        source, key = row['evidence'].split(' | ')
        if source == 'clip_validation.json':
            value = 100 * clip['models'][key]['correct'] / clip['pairs']
        elif source == 'geometry.json':
            value = 100 * geometry[key]
        else:
            continue
        if not math.isclose(value, float(row['accuracy_percent']), abs_tol=0.05001):
            raise ValueError(f"Shared validation accuracy differs for {row['judge']}")
        row['accuracy_percent'] = f'{value:.1f}'
    return rows


def synthetic_table(paper_evidence, dpo_report):
    """Interpolate each seed at the published preservation error, then average four seeds."""
    ot = json.loads((paper_evidence / 'dpo_ablation/original-ot-results.json').read_text())['rows']
    dpo = {row['world']: row['mean_percent'] for row in dpo_report['matched_preservation']
           if row['steps'] == 8000 and row['all_four_seeds_bracketed']}
    rows = []
    settings = [(f'styles{n}_rank8', 'learned') for n in (3, 8, 16, 32)]
    settings += [('styles3_rank8', f'oracle_noise{noise}') for noise in ('0', '0.1', '0.25', '0.5', '1')]
    for world, condition in settings:
        methods = []
        for method in ('preference', 'projected_isotropic'):
            by_seed = []
            for seed in range(4):
                candidates = [dict(r, source=str(r['spec'])) for r in ot if
                              (r['world'], r['condition'], r['seed'], r['spec']['method'], r['step'])
                              == (world, condition, seed, method, 400)]
                estimate = bracket(candidates, 0.10)['value']
                if estimate is None:
                    raise ValueError(f'No measurements bracket the target for {world}/{condition}/{seed}')
                by_seed.append(100 * estimate)
            methods.append(mean(by_seed))
        spot, isotropic = methods
        rows.append(dict(world=world, condition=condition, spot_pct=round(spot, 1),
                         isotropic_pct=round(isotropic, 1), dpo_pct=round(dpo[world], 1),
                         gain_pp=round(spot-isotropic, 1)))
    return rows


def diffusion_table(data):
    """Tabulate four matched final-two-step methods in floating-point and PNG score domains."""
    with (data/'pickscore-checkpoints.csv').open(newline='') as stream:
        checkpoints = {(r['method'], int(r['update'])): r for r in csv.DictReader(stream)}
    summary = json.loads((data/'external-summary.json').read_text())['models_vs_original_sd15']
    rows = []
    for name, key in [('SPOT', 'ot'), ('SPOT, 2× learning rate', 'ot-lr2e5'),
                      ('SPOT, 2× preservation weight', 'ot-pres002'), ('DPO, final 2 steps', 'dpo-last2')]:
        for step in (50, 100, 150):
            r = checkpoints[name, step]
            rows.append(dict(method=name, update=step, evaluator='PickScore', image_domain='float',
                             pairs=800, gain=float(r['pickscore_gain']), win_percent=100*float(r['pickscore_win_fraction'])))
        for evaluator, metric in [('PickScore', 'pickscore_png'), ('HPSv3', 'hpsv3')]:
            r = summary[key][metric]
            rows.append(dict(method=name, update=150, evaluator=evaluator, image_domain='PNG', pairs=748,
                             gain=r['gain']['mean'], win_percent=100*r['win_fraction']['mean']))
    return rows
