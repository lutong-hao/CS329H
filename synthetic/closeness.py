"""Post-hoc teacher-content matching and original-student preservation.

Uses only saved checkpoints. True subspaces are evaluation oracles, never
training inputs. Sliced W2 averages exact 1D empirical transport over directions.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import time

import numpy as np
import torch

from .models import Denoiser, freeze
from .run import draw_model, load_state, save_json
from .world import World


def directions(dim, count=256, seed=1701):
    if dim == 2:
        angle = torch.arange(count, dtype=torch.float32) * torch.pi / count
        return torch.stack([angle.cos(), angle.sin()])
    g = torch.Generator().manual_seed(seed)
    result = torch.randn(dim, count, generator=g)
    return result / result.norm(dim=0, keepdim=True)


def sorted_projections(x, basis):
    # Keep contexts separate: match samples only within the same prompt.
    return (x @ basis).sort(dim=1).values


def sliced_w2_squared(x, y, basis):
    return (sorted_projections(x, basis) - sorted_projections(y, basis)).square().mean()


def evaluate(root, seed, n=256, projections=256):
    start = time.monotonic()
    run = root / f'seed{seed}'
    locked = json.loads((run / 'protocol.json').read_text())
    cfg, protocol = locked['base_config'], locked['protocol']
    torch.set_num_threads(cfg['threads'])
    world = World(cfg)
    source = Path(protocol.get('generator_sources', {}).get(str(seed), str(run / 'generators')))

    def model(kind, path):
        m = Denoiser(cfg['dim'], cfg[kind + '_hidden'], cfg[kind + '_depth'])
        m.load_state_dict(load_state(path, 'cpu'))
        return freeze(m)

    original = model('student', source / 'checkpoints/student.pt')
    teacher = model('teacher', source / 'checkpoints/teacher.pt')
    c = world.contexts['test']
    active_directions = directions(cfg['rank'], projections)
    null_directions = directions(cfg['dim'] - cfg['rank'], projections)
    importance = world.eigenvalues.sqrt()

    with torch.no_grad():
        torch.manual_seed(seed + 1601)
        noise = torch.randn(len(c), n, cfg['dim'])
        x0 = draw_model(original, c, n, cfg, noise)
        xt = draw_model(teacher, c, n, cfg)
        xt_fresh = draw_model(teacher, c, n, cfg)
        x0_fresh = draw_model(original, c, n, cfg)
        teacher_content = sorted_projections((xt @ world.U) * importance, active_directions)
        original_other = sorted_projections(x0 @ world.V, null_directions)
        teacher_scores = world.utility(xt, c[:, None]).sort(dim=1).values
        w = c @ world.A
        unit_w = w / w.norm(dim=-1, keepdim=True).clamp_min(1e-12)

        def measure(name, x):
            content = sorted_projections((x @ world.U) * importance, active_directions)
            other = sorted_projections(x @ world.V, null_directions)
            dt = (content - teacher_content).square().mean().item()
            d0 = (other - original_other).square().mean().item()
            delta = x - x0
            null_paired = (delta @ world.V).square().sum(-1).mean().item()
            parallel = (delta * unit_w[:, None]).sum(-1).square().mean().item()
            tangent = (delta @ world.U).square().sum(-1).mean().item() - parallel
            score_w2 = (world.utility(x, c[:, None]).sort(dim=1).values - teacher_scores).square().mean().item()
            return dict(seed=seed, condition=name, teacher_content_sw2_squared=dt,
                        original_other_sw2_squared=d0, true_null_paired_drift=null_paired,
                        prompt_neutral_paired_drift=null_paired + max(0., tangent),
                        utility_w2_squared=score_w2,
                        content_distance_to_catalog=world.stats(x, c)['content_distance_to_catalog'])

        rows = [measure('original', x0), measure('teacher_reference', xt),
                measure('teacher_fresh', xt_fresh), measure('original_fresh', x0_fresh)]
        paths = [(entry['name'], run / f"conditions/{entry['name']}/checkpoints/{entry['name']}.pt")
                 for entry in protocol['conditions']]
        paths += [(name, root / f'context_coverage/seed{seed}/{name}/checkpoints/{name}.pt')
                  for name in ['mlp_256', 'oracle_256']]
        for name, path in paths:
            adapted = model('student', path)
            rows.append(measure(name, draw_model(adapted, c, n, cfg, noise)))
        dt0 = rows[0]['teacher_content_sw2_squared']
        d0t = rows[1]['original_other_sw2_squared']
        assert dt0 > 0 and d0t > 0
        for row in rows:
            row['normalized_teacher_error'] = row['teacher_content_sw2_squared'] / dt0
            row['normalized_preservation_error'] = row['original_other_sw2_squared'] / d0t
        result = dict(seed=seed, samples_per_context=n, projections=projections,
                      held_out_contexts=len(c), rows=rows, wall_seconds=time.monotonic()-start,
                      teacher_error_denominator=dt0, preservation_error_denominator=d0t,
                      evaluation_seed=seed+1601,
                      note='Fresh draws; all saved endpoints; no training or test-based selection. '
                           'Content weighted by sqrt(eigenvalues of A A^T). Uniform directions '
                           'on a semicircle in 2D, fixed Gaussian unit directions otherwise. '
                           'Original and adapted outputs share initial noise. Teacher references '
                           'are independent. Reference teacher is an exact sample anchor; '
                           'teacher_fresh measures independent-draw sampling mismatch. '
                           'SW2 is sliced Wasserstein, not full multivariate Wasserstein.')
    save_json(root / f'closeness/seed{seed}.json', result)
    print(json.dumps({'seed': seed, 'evaluated': len(rows), 'seconds': result['wall_seconds']}), flush=True)


def report(root):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    destination = root / 'closeness'
    seeds = json.loads((root / 'seed0/protocol.json').read_text())['protocol']['seeds']
    rows = [r for seed in seeds for r in json.loads((destination / f'seed{seed}.json').read_text())['rows']]
    names = list(dict.fromkeys(r['condition'] for r in rows))
    metrics = [m for m in rows[0] if m not in ['seed', 'condition']]
    summary = []
    for name in names:
        selected = [r for r in rows if r['condition'] == name]
        summary.append({'condition': name, **{m + suffix: float(fn([r[m] for r in selected]))
            for m in metrics for suffix, fn in [('_mean', np.mean), ('_std', lambda x: np.std(x, ddof=1))]}})
    for filename, data in [('metrics.csv', rows), ('summary.csv', summary)]:
        with (destination / filename).open('w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=list(data[0]))
            writer.writeheader()
            writer.writerows(data)
    save_json(destination / 'summary.json', {'rows': summary})
    lookup = {r['condition']: r for r in summary}
    plt.rcParams.update({'font.size': 11, 'axes.spines.top': False, 'axes.spines.right': False})
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.2), constrained_layout=True)
    series = [('lambda_0', 'Penalty 0', '#d37647'), ('baseline', 'Penalty 0.1', '#398da8'),
              ('lambda_1', 'Penalty 1', '#517c49'), ('steps_1200', 'Penalty 0.1; 1,200 steps', '#7461ac'),
              ('euclidean_0', 'Euclidean OT; penalty 0', '#bba02e'),
              ('euclidean_1', 'Euclidean OT; penalty 1', '#777777')]
    for ax, zoom in zip(axes, [False, True]):
        for name, label, color in series:
            r = lookup[name]
            ax.errorbar(r['normalized_teacher_error_mean'], r['normalized_preservation_error_mean'],
                        xerr=r['normalized_teacher_error_std'], yerr=r['normalized_preservation_error_std'],
                        fmt='o', color=color, capsize=3, label=label, markersize=7)
        ax.scatter([0], [0], marker='*', color='black', s=140, label='Desired (population)')
        ax.set_xlabel('Teacher content mismatch / initial mismatch')
        ax.set_ylabel('Original-style mismatch / teacher style mismatch')
        ax.set_title('Closer to bottom left is better' if not zoom else 'Preservation region enlarged')
        ax.grid(alpha=.18)
        if zoom:
            ax.set_xlim(-.02, 1.05)
            ax.set_ylim(-.006, .12)
        else:
            ax.scatter([1, 0], [0, 1], marker='s', color='black', s=40)
            ax.annotate('Original student', (1, 0), xytext=(-3, 10), textcoords='offset points', ha='right')
            ax.annotate('Teacher reference', (0, 1), xytext=(7, -3), textcoords='offset points')
            ax.set_xlim(-.05, 1.12)
            ax.set_ylim(-.04, 1.1)
            ax.legend(loc='upper right', fontsize=8)
    fig.suptitle('Teacher where it matters; original student elsewhere\nThree seeds, 32 held-out prompts/seed; mean ± seed SD', fontsize=13)
    fig.savefig(destination / 'tradeoff.png', dpi=160)
    plt.close(fig)
    early, late = lookup['baseline'], lookup['steps_1200']
    unpenalized = lookup['lambda_0']
    lines = ['# Direct selective-closeness evaluation', '',
             'All 78 saved adaptations were evaluated locally without training or changing the OT + penalty objective. '
             'Each seed uses 32 held-out prompts, 256 fresh samples per prompt, and 256 projection directions. '
             'Directions and samples are shared across conditions. Reported uncertainties are standard deviations across three seeds.', '',
             f"The baseline reduces normalized teacher-content mismatch from 1 to {early['normalized_teacher_error_mean']:.3f} "
             f"at 400 updates and {late['normalized_teacher_error_mean']:.3f} at 1,200 updates. "
             f"At 400 updates, adding penalty 0.1 reduces preservation error from {unpenalized['normalized_preservation_error_mean']:.4f} "
             f"to {early['normalized_preservation_error_mean']:.4f}, while content mismatch changes little. "
             'Thus the student does move closer to the teacher in content even though its prototype distance increases. '
             'These are separate properties; prototype distance alone was insufficient to establish whether distillation was moving closer.', '',
             '## Definitions', '',
             'Let U span the true global preference subspace, V its orthogonal complement, and L = diag(sqrt(eigenvalues of A A^T)). '
             'For each prompt independently, compare distributions of L U^T x to the teacher and V^T x to the original student. '
             'Average squared sliced Wasserstein (SW2) distances over prompts. SW2 projects to unit directions and averages exact '
             '1D transport costs obtained by sorting equal-size samples. This is a finite-direction approximation to sliced '
             'Wasserstein, not an exact multivariate Wasserstein computation.', '',
             'Divide teacher mismatch by the original-to-teacher content mismatch; divide preservation mismatch by the '
             'teacher-to-original complement mismatch. Ratios are computed within each seed and then averaged. '
             'The original reference is (1, 0), the teacher reference (0, 1), and the population goal (0, 0). '
             'Lower is better on both axes. Values can exceed 1 and are never clipped. '
             'In the current flat spectrum, weighting content changes units but not its normalized score.', '',
             '## All endpoints', '',
             '| Condition | Teacher content error | Preservation error | Prototype distance |',
             '|---|---:|---:|---:|']
    for name in names:
        r = lookup[name]
        values = [f"{r[m+'_mean']:.3f} ± {r[m+'_std']:.3f}" for m in
                  ['normalized_teacher_error', 'normalized_preservation_error', 'content_distance_to_catalog']]
        lines.append('| ' + name + ' | ' + ' | '.join(values) + ' |')
    lines += ['', '## Interpretation and limits', '',
              'A larger distance to the nearest content prototype does not imply a larger distance to the teacher distribution. '
              'Prototype validity and conditional teacher matching answer different questions and must be reported separately.', '',
              'The teacher_reference row uses the actual reference samples, so its zero content mismatch is algebraic. '
              'teacher_fresh compares independent draws from the same teacher and estimates the sampling mismatch; '
              'original_fresh analogously measures complement sampling mismatch. These are reference scales, not rigorous lower bounds. '
              'The original/adapted common-noise coupling reduces variance and gives original preservation error exactly zero. '
              'This finite-sample design can favor highly correlated models; population equality cannot be certified by a small empirical score.', '',
              'CSV files also record the same-noise squared null-space drift, which tests preservation of individual outputs '
              'and is stronger than merely matching distributions. prompt_neutral_paired_drift includes all directions '
              'orthogonal to Ac for that prompt; it includes both global null-space drift and utility-neutral content drift.', '',
              'The current oracle OT cost sees only the scalar reward direction Ac per prompt. Full global-content matching '
              'is a deliberately stronger evaluation target. The true U, V and importance weights are used only for evaluation. '
              'A learned-geometry evaluation on real data would be a proxy and should be checked against independent judgments.', '',
              'Matching the two marginal distributions alone does not establish their desired joint dependence. '
              'If independence of content and style is required, evaluate a separate joint target made from independent '
              'teacher-content and original-student-style draws; that target must remain evaluation-only.', '',
              'Reproduce:', '', '```bash',
              'bash scripts/python.sh -m synthetic.closeness --seed 0',
              'bash scripts/python.sh -m synthetic.closeness --seed 1',
              'bash scripts/python.sh -m synthetic.closeness --seed 2',
              'bash scripts/python.sh -m synthetic.closeness --report', '```', '']
    (destination / 'RESULTS.md').write_text('\n'.join(lines))
    print('Wrote closeness report, full tables and tradeoff.png.', flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--directory', default='results/focused')
    parser.add_argument('--seed', type=int)
    parser.add_argument('--samples', type=int, default=256)
    parser.add_argument('--projections', type=int, default=256)
    parser.add_argument('--report', action='store_true')
    args = parser.parse_args()
    if args.seed is not None:
        evaluate(Path(args.directory), args.seed, args.samples, args.projections)
    if args.report:
        report(Path(args.directory))
    if args.seed is None and not args.report:
        parser.error('Specify --seed or --report')


if __name__ == '__main__':
    main()
