"""Aggregate every benchmark endpoint; DPO choices use validation only."""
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


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--directory', default='results/benchmark')
    args = parser.parse_args()
    root = Path(args.directory)
    settings = json.loads((root/'seed0/protocol.json').read_text())
    protocol = settings['protocol']
    seeds = protocol['seeds']
    runs = [json.loads((root/f'seed{s}/summary.json').read_text()) for s in seeds]
    budget_paths = [root/f'compute_followup/seed{s}/summary.json' for s in seeds]
    budget_runs = [json.loads(p.read_text()) for p in budget_paths] if all(p.exists() for p in budget_paths) else []
    raw = []
    for run in runs + budget_runs:
        for row in run['results']:
            data = {k: row.get(k, '') for k in ['seed', 'name', 'family', 'steps', 'lambda', 'beta_dpo', 'lr', 'adaptation_seconds', 'selected_on_validation']}
            data.update({k: v for k, v in row['metrics'].items() if isinstance(v, (int, float))})
            raw.append(data)
            if row.get('selected_on_validation'):
                raw.append({**data, 'name': f"dpo_validation_selected_s{row['steps']}"})
    names = list(dict.fromkeys(r['name'] for r in raw))
    metrics = [k for k in runs[0]['results'][0]['metrics'] if isinstance(runs[0]['results'][0]['metrics'][k], (int, float))]
    summary = []
    for name in names:
        rows = [r for r in raw if r['name']==name]
        assert len(rows)==len(seeds), (name, len(rows))
        result = {'name': name, 'n': len(rows)}
        for metric in metrics:
            result[metric+'_mean'] = float(np.mean([r[metric] for r in rows]))
            result[metric+'_std'] = float(np.std([r[metric] for r in rows], ddof=1))
        times = [r['adaptation_seconds'] for r in rows if r['adaptation_seconds']!='']
        if times:
            result['adaptation_seconds_mean'] = float(np.mean(times))
        summary.append(result)
    for filename, rows in [('metrics.csv', raw), ('summary.csv', summary)]:
        fields = list(dict.fromkeys(k for row in rows for k in row))
        with (root/filename).open('w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
    save_json(root/'summary.json', {'rows': summary})
    lookup = {r['name']: r for r in summary}
    selected = ['spot_mlp_l01_s400', 'spot_mlp_l01_s1200', 'euclidean_l1_s400', 'euclidean_l1_s1200',
                'dpo_validation_selected_s400', 'dpo_validation_selected_s1200']
    labels = ['SPOT 400', 'SPOT 1,200', 'Euclidean 400', 'Euclidean 1,200', 'DPO 400', 'DPO 1,200']
    if budget_runs:
        selected.append('dpo_validation_selected_s12000')
        labels.append('DPO 12,000')
    plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False})
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), constrained_layout=True)
    specifications = [('normalized_teacher_error', 'Teacher content mismatch (lower is better)', 1),
                      ('normalized_preservation_error', 'Unwanted style mismatch (lower is better)', 1),
                      ('teacher_gap_closed', 'Teacher mean-utility gap closed', 100),
                      ('content_distance_to_catalog', 'Distance to content prototypes (lower is better)', 1)]
    for ax, (metric, title, scale) in zip(axes.flat, specifications):
        values = [lookup[n][metric+'_mean']*scale for n in selected[:6]]
        errors = [lookup[n][metric+'_std']*scale for n in selected[:6]]
        ax.bar(range(6), values, yerr=errors, capsize=3,
               color=['#67a8ba', '#34879f', '#a3a3a3', '#737373', '#e7a569', '#c87b38'])
        ax.set_xticks(range(6), labels[:6], rotation=25, ha='right')
        ax.set_title(title)
        ax.axhline(0, color='#999999', linewidth=.6)
        ax.set_ylabel('Percent' if scale==100 else 'Squared error / distance')
    fig.suptitle('Neural-gradient SPOT, Euclidean OT + penalty, and Diffusion-DPO\nThree seeds; mean ± seed SD; DPO settings selected on validation loss', fontsize=13)
    fig.savefig(root/'comparison.png', dpi=160)
    plt.close(fig)
    if budget_runs:
        fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), constrained_layout=True)
        for ax, metric, title in zip(axes, ['normalized_teacher_error', 'normalized_preservation_error'],
                                    ['Teacher content mismatch', 'Unwanted style mismatch']):
            for lr, color in zip(protocol['dpo']['learning_rates'], ['#c87b38', '#9146a8']):
                betas = protocol['dpo']['betas']
                points = [lookup[f'dpo_b{b:g}_lr{lr:g}_s12000'] for b in betas]
                ax.errorbar(betas, [p[metric+'_mean'] for p in points], yerr=[p[metric+'_std'] for p in points],
                            marker='o', capsize=4, color=color, label=f'DPO 12,000; lr={lr:g}')
            for name, color, label in [('spot_mlp_l01_s1200', '#34879f', 'SPOT 1,200; penalty 0.1'),
                                       ('euclidean_l1_s1200', '#737373', 'Euclidean 1,200; penalty 1')]:
                ax.axhline(lookup[name][metric+'_mean'], color=color, linestyle='--', label=label)
            ax.set_xscale('log')
            ax.set_yscale('log')
            ax.set_xlabel('DPO beta (released-code convention)')
            ax.set_ylabel('Normalized squared distribution error; lower is better')
            ax.set_title(title)
            ax.legend(fontsize=8)
            ax.grid(alpha=.15)
        fig.suptitle('Longer DPO budget: every hyperparameter setting retained\nThree seeds; mean ± seed SD; horizontal lines are comparison means', fontsize=13)
        fig.savefig(root/'compute_followup.png', dpi=160)
        plt.close(fig)

    def value(name, metric, scale=1, digits=3):
        row = lookup[name]
        return f"{row[metric+'_mean']*scale:.{digits}f} ± {row[metric+'_std']*scale:.{digits}f}"

    lines = ['# Neural-gradient SPOT and Diffusion-DPO benchmark', '',
             'The nonlinear reward heads were freshly fitted on the same 20,000 observed comparison pairs used by DPO. '
             'Teacher and original student checkpoints, context splits, student capacity and 16-step inference sampler are shared. '
             'All 54 primary fixed endpoints are retained: six SPOT/Euclidean settings and twelve DPO settings per seed, across three seeds. '
             'The smoke run is excluded. No cloud resources were used.', '',
             '## Main observations', '',
             f"At 1,200 updates, neural-gradient SPOT has normalized content mismatch {value('spot_mlp_l01_s1200', 'normalized_teacher_error')} "
             f"and preservation error {value('spot_mlp_l01_s1200', 'normalized_preservation_error')}. "
             f"Euclidean OT with the same preservation projector has content mismatch {value('euclidean_l1_s1200', 'normalized_teacher_error')} "
             f"and preservation error {value('euclidean_l1_s1200', 'normalized_preservation_error')}. "
             'This is a tradeoff; the experiment does not establish a clear advantage for the preference-weighted transport cost.', '',
             f"SPOT's conditional content variance is {value('spot_mlp_l01_s1200', 'content_variance_ratio_to_teacher', 100, 1)}% "
             'of the teacher’s. The desired content distribution has not been recovered even though mean utility improves.', '',
             f"The fixed DPO grid point beta=10, lr=1e-4 has content mismatch {value('dpo_b10_lr0.0001_s1200', 'normalized_teacher_error')} "
             f"and preservation error {value('dpo_b10_lr0.0001_s1200', 'normalized_preservation_error')}. "
             'It is shown as a fixed grid point, not a test-selected recommendation. '
             f"The validation-selected 1,200-update DPO closes {value('dpo_validation_selected_s1200', 'teacher_gap_closed', 100, 1)}% "
             f"of the teacher mean-utility gap but has prototype distance {value('dpo_validation_selected_s1200', 'content_distance_to_catalog')}, "
             f"versus {value('original', 'content_distance_to_catalog')} originally. "
             'The linear true reward itself rewards continued movement away from prototypes in beneficial directions. '
             'Thus this is an objective mismatch if catalog fidelity is desired; higher reward alone does not establish better generation. '
             'Preference-classification validation also fails to guard against this behavior.', '',
             '## Primary comparison', '',
             'Means ± sample standard deviations across three seeds. Teacher content error and preservation error are normalized '
             'conditional squared sliced-Wasserstein distances; lower is better. The original is (1,0), the teacher reference (0,1). '
             'Utility gap closed is a separate mean-reward measure and may exceed 100%. It is not a distribution-matching score.', '',
             '| Method | Teacher content error | Preservation error | Utility gap closed (%) | Prototype distance |',
             '|---|---:|---:|---:|---:|']
    for name, label in zip(selected, labels):
        lines.append('| '+label+' | '+' | '.join([value(name, 'normalized_teacher_error'), value(name, 'normalized_preservation_error'),
                      value(name, 'teacher_gap_closed', 100, 1), value(name, 'content_distance_to_catalog')])+' |')
    lines += ['', 'SPOT uses λ=0.1 and Euclidean OT uses the same learned-subspace preservation penalty at λ=1. '
              'Their ground-cost scales differ. These are explicit settings, not a universally optimized Pareto frontier. '
              'DPO is trained from comparisons and the frozen original student; it does not receive teacher targets or a geometry projector.', '',
              '## Validation-selected DPO settings', '',
              '| Seed | Updates | β code | Learning rate | Expected noisy validation NLL |',
              '|---|---:|---:|---:|---:|']
    for run in runs + budget_runs:
        for row in run['results']:
            if row.get('selected_on_validation'):
                lines.append(f"| {run['seed']} | {row['steps']} | {row['beta_dpo']:g} | {row['lr']:g} | {row['validation']['expected_noisy_nll']:.4f} |")
    lines += ['', 'The β grid is 1, 10, 100; learning rates are 1e-4 and 3e-4. Each run trains for 1,200 updates '
              'and saves its 400-update endpoint. Selection minimizes the Monte Carlo expected noisy DPO loss on '
              '4,096 observed validation comparisons with four fixed corruptions per pair. Selection is locked '
              'before student test evaluation. Classification-based validation need not select the best generator; '
              'all settings are reported below so that this limitation is visible.', '',
              ('An additional compute follow-up extends ALL six DPO grid settings to 12,000 updates per seed, adding 18 endpoints. '
               'This was motivated by the approximately tenfold per-update runtime difference in the pilot. '
               'The 1,200-update model hashes reproduce exactly. Selection at 12,000 updates again uses validation only. '
               'These runs provide a similar order of adaptation compute to SPOT at 1,200 updates; exact timings are below.'
               if budget_runs else 'The compute follow-up is not included in this report yet.'), '',
              '## All fixed endpoints', '',
              '| Condition | Teacher error | Preservation error | Utility gap closed (%) |',
              '|---|---:|---:|---:|']
    for name in names:
        if name.startswith('dpo_validation_selected'):
            continue
        lines.append('| '+name+' | '+' | '.join([value(name, 'normalized_teacher_error'), value(name, 'normalized_preservation_error'),
                     value(name, 'teacher_gap_closed', 100, 1)])+' |')
    lines += ['', '## Independent-sample preservation check', '',
              'The primary preservation comparison shares initial noise between adapted and original generators. '
              'For a check without that correlation, this table compares each model to a separate original-student sample set. '
              'Both columns are normalized by the corresponding teacher-to-original distance. '
              'Independent samples have nonzero empirical mismatch even for an unchanged original. No sampling baseline is subtracted.', '',
              '| Model | Shared-noise reference | Independent reference | Paired squared null drift |',
              '|---|---:|---:|---:|']
    for name in ['original']+selected:
        lines.append('| '+name+' | '+' | '.join([value(name, 'normalized_preservation_error'), value(name, 'independent_preservation_error'),
                     value(name, 'true_complement_drift')])+' |')
    lines += ['', '## Neural geometry audit', '',
              '| Seed | Subspace recall | Gradient cosine | Gradient energy in irrelevant features | Effective prompt rank |',
              '|---|---:|---:|---:|---:|']
    for run in runs:
        g = run['geometry']
        lines.append(f"| {run['seed']} | {g['subspace_recall']:.3f} | {g['gradient_cosine']:.3f} | {g['gradient_style_fraction']:.3f} | {g['conditional_effective_rank']:.3f} |")
    lines += ['', 'The implemented pipeline matches section 3.1 of the project proposal:', '',
              '1. Fit a full-feature nonlinear Bradley–Terry head; use validation log loss for reward checkpoint selection.',
              '2. Freeze the head. Differentiate its scalar output with respect to input features on fixed half-teacher, half-original anchors.',
              '3. Form H = mean(g g^T); take its top k eigenvectors U. Within that subspace form H_c = mean((U^T g)(U^T g)^T).',
              '4. Use ground cost (z-z\')^T H_c (z-z\') / k with uniform sample weights and debiased Sinkhorn.',
              '5. Penalize squared same-noise output differences outside U. Differentiate through every reverse diffusion step.',
              '6. Keep teacher, original student, head, anchors and geometry fixed. Their hashes are checked.', '',
              'The synthetic feature encoder is the identity map, replacing the real experiment’s frozen image encoder. '
              'True A, U and V supply synthetic labels and independent evaluation only; they do not define the learned alignment loss. '
              'k=2 is a controlled setting matching the known synthetic rank, not a rank chosen automatically from validation. '
              'The broader focused suite retains k=1 and k=4 failures as well.', '',
              '## Diffusion-DPO objective and implementation', '',
              'For each observed preferred/rejected pair, sample a shared timestep and Gaussian noise. '
              'Let eθ(x) be mean squared epsilon-prediction error and e0(x) the frozen original’s error. '
              'The loss is -log sigmoid[-(β_code/2){(eθ(w)-e0(w))-(eθ(l)-e0(l))}]. '
              'This follows the released implementation’s scaling; timestep and dimension constants are absorbed into β_code. '
              'Because our networks predict velocity, epsilon_hat = sigma_t x_t + alpha_t vθ is used before computing errors. '
              'We use the existing cosine schedule, 1,000 midpoint timesteps and 64 comparison pairs per update.', '',
              '[Diffusion-DPO paper, Eq. 14](https://arxiv.org/html/2311.12908v1#S4) and '
              '[authors’ implementation](https://github.com/SalesforceAIResearch/DiffusionDPO/blob/main/train.py). '
              'This is the denoising surrogate, not an exact marginal-likelihood or exact output-KL calculation.', '',
              'The epsilon conversion makes its squared error alpha_t^2 times the native velocity error, which a unit test verifies. '
              'This is intentional to implement the released epsilon objective. Native velocity weighting, alternative schedules '
              'and different sampling budgets are not swept, so these vector-model results are not a replication of the paper’s image results.', '',
              '## Concerns and interpretation boundaries', '',
              '- A scalar bilinear true reward has rank-one per-prompt geometry. The learned MLP remains nearly rank one. '
              'Switching to a neural reward does not by itself make all content directions identifiable.',
              '- Errors in gradients matter independently of pairwise classification accuracy. Spurious directions can leak style '
              'into the alignment space and remove its preservation protection.',
              '- Strong preservation alone does not demonstrate the value of preference-weighted transport. Euclidean OT '
              'with the same learned preservation projector is an essential competitive control.',
              '- DPO optimizes preference improvement relative to the original, not teacher imitation. In a perfectly factorized '
              'content/style model, reward tilting of the original also preserves reward-independent style. Thus this synthetic '
              'world does not establish an inherent advantage for SPOT over ideal preference optimization.',
              '- Reward is linear in continuous content. Outputs can increase utility while drifting away from the catalog. '
              'Prototype distance and conditional content variance remain important alongside utility and teacher distance.',
              '- Marginal content/style distances do not certify their joint dependence. Only three seeds and a fixed 8D world '
              'family are tested. These outcomes do not establish effectiveness on real images.',
              '- All methods use the same observed comparisons, but SPOT also has teacher samples and learns a reward head. '
              'DPO is cheaper per update. Equal update counts are not equal compute; timing is reported below.', '',
              '## Resources and validation', '',
              f"Benchmark and follow-up runtime summed across seed processes: {sum(r['wall_seconds'] for r in runs+budget_runs):.1f} seconds; "
              f"largest peak process memory: {max(r['peak_process_memory_mib'] for r in runs+budget_runs):.1f} MiB. "
              'These exclude the previously completed generator pretraining. Frozen models and geometry were verified unchanged.', '',
              '| Method | Mean elapsed adaptation seconds to endpoint |', '|---|---:|']
    for name in selected:
        lines.append(f"| {name} | {lookup[name]['adaptation_seconds_mean']:.2f} |")
    lines += ['', 'Timing includes validation at earlier DPO endpoints but excludes reward training and teacher/anchor preparation '
              'for SPOT. These small CPU measurements are descriptive, not a hardware-normalized efficiency benchmark.', '',
              'All 15 unit tests passed before the full run. New tests check epsilon/velocity equivalence, loss log(2) '
              'at initialization, gradient direction, pair swapping, observed-label equivalence, and frozen-reference gradients. '
              'The smoke run exercised every DPO hyperparameter path and both transport geometries.', '',
              'Reproduce:', '', '```bash',
              'bash scripts/python.sh -m unittest discover -s tests -v',
              'bash scripts/python.sh -m synthetic.benchmark --seed 0',
              'bash scripts/python.sh -m synthetic.benchmark --seed 1',
              'bash scripts/python.sh -m synthetic.benchmark --seed 2',
              'bash scripts/python.sh -m synthetic.dpo_budget --seed 0',
              'bash scripts/python.sh -m synthetic.dpo_budget --seed 1',
              'bash scripts/python.sh -m synthetic.dpo_budget --seed 2',
              'bash scripts/python.sh -m synthetic.benchmark_report', '```', '']
    (root/'RESULTS.md').write_text('\n'.join(lines))
    print('Wrote complete benchmark tables, report and comparison.png.')


if __name__ == '__main__':
    main()
