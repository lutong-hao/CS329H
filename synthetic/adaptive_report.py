"""Report all predeclared reward and refresh conditions, with paired seed effects."""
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


def summarize(rows, keys):
    return {part:value for key in keys for part,value in [
        (key+'_mean',float(np.mean([row[key] for row in rows]))),
        (key+'_std',float(np.std([row[key] for row in rows],ddof=1)))]}


def write_csv(path, rows):
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with path.open('w',newline='') as handle:
        writer = csv.DictWriter(handle,fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--directory',default='results/adaptive')
    args = parser.parse_args()
    root = Path(args.directory)
    protocol = json.loads((root/'seed0/protocol.json').read_text())['protocol']
    seeds = protocol['seeds']
    runs = [json.loads((root/f'seed{seed}/summary.json').read_text()) for seed in seeds]
    student_paths = [root/f'student_only/seed{seed}/summary.json' for seed in seeds]
    student_runs = [json.loads(path.read_text()) for path in student_paths] if all(path.exists() for path in student_paths) else []
    assert all(run['status']=='complete' for run in runs)
    metrics = ['normalized_teacher_error','normalized_preservation_error','independent_preservation_error',
               'true_complement_drift','teacher_gap_closed','content_variance_ratio_to_teacher',
               'content_distance_to_catalog','utility_w2_squared']
    raw,summary,reward_raw,reward_summary,paired = [],[],[],[],[]
    for run in runs:
        for row in run['results']:
            raw.append({'seed':run['seed'],'name':row['name'],'reward':row['reward'],'mode':row['mode'],
                        **{key:row['metrics'][key] for key in metrics},
                        'adaptation_seconds':row['adaptation_seconds'],
                        'final_gradient_cosine':row['current_student_gradient_audit']['gradient_cosine'],
                        'final_style_gradient_fraction':row['current_student_gradient_audit']['gradient_style_fraction'],
                        'final_reward_excess_nll':row['current_student_pair_audit']['expected_excess_nll'],
                        'H_relative_change':row['refresh_history'][-1]['H_relative_change_from_initial'] if row['refresh_history'] else 0.,
                        'projector_change':row['refresh_history'][-1]['projector_change_from_initial'] if row['refresh_history'] else 0.})
        for row in run['rewards']:
            reward_raw.append({'seed':run['seed'],'name':row['name'],
                'parameters':row['metrics']['parameter_count'],'selected_step':row['metrics']['selected_step'],
                'training_seconds':row['training_seconds'],
                'validation_nll':row['metrics']['validation_observed']['nll'],
                **{'catalog_'+key:row['catalog_test'][key] for key in
                   ['nll','accuracy','oracle_nll','oracle_accuracy','expected_excess_nll','probability_rmse']},
                'broad_excess_nll':row['broad_test']['expected_excess_nll'],
                'generator_excess_nll':row['heldout_generator_pairs']['expected_excess_nll'],
                **{key:row['heldout_generator_gradients'][key] for key in
                   ['gradient_cosine','gradient_style_fraction','gradient_relative_mse','subspace_recall',
                    'conditional_effective_rank','H_trace']}})
    for name in dict.fromkeys(row['name'] for row in raw):
        rows = [row for row in raw if row['name']==name]
        assert len(rows)==len(seeds)
        summary.append({'name':name,**summarize(rows,[key for key in rows[0] if key not in ['seed','name','reward','mode']])})
    for name in protocol['reward_recipes']:
        rows = [row for row in reward_raw if row['name']==name]
        assert len(rows)==len(seeds)
        reward_summary.append({'name':name,**summarize(rows,[key for key in rows[0] if key not in ['seed','name']])})
    for reward in protocol['adapt_rewards']:
        for mode in protocol['modes'][1:]:
            deltas = []
            for seed in seeds:
                reference = next(row for row in raw if row['seed']==seed and row['name']==reward+'__fixed')
                current = next(row for row in raw if row['seed']==seed and row['name']==reward+'__'+mode)
                deltas.append({key:current[key]-reference[key] for key in metrics})
            paired.append({'reward':reward,'mode':mode,**summarize(deltas,metrics),
                           'content_deltas_by_seed':[row['normalized_teacher_error'] for row in deltas],
                           'preservation_deltas_by_seed':[row['normalized_preservation_error'] for row in deltas]})
    for filename,rows in [('metrics.csv',raw),('summary.csv',summary),('reward_metrics.csv',reward_raw),
                          ('reward_summary.csv',reward_summary),('paired_differences.csv',paired)]:
        write_csv(root/filename,rows)
    student_raw = [{'seed':run['seed'],'name':row['name'],**{key:row['metrics'][key] for key in metrics}}
                   for run in student_runs for row in run['results']]
    student_summary = [{'name':name,**summarize([r for r in student_raw if r['name']==name],metrics)}
                       for name in dict.fromkeys(row['name'] for row in student_raw)]
    if student_raw:
        write_csv(root/'student_only.csv',student_raw)
    all_runs = runs+student_runs
    save_json(root/'summary.json',{'conditions':summary,'rewards':reward_summary,'paired_differences':paired,
        'student_only':student_summary,'seeds':seeds,'completed_endpoints':len(raw)+len(student_raw),
        'peak_rss_mib':max(run['peak_rss_mib'] for run in all_runs),
        'wall_seconds_sum':sum(run['wall_seconds'] for run in all_runs)})
    lookup = {row['name']:row for row in summary}
    reward_lookup = {row['name']:row for row in reward_summary}
    labels = {'baseline':'20k · width 128','longer_training':'20k · longer training',
              'more_data':'200k · width 128','larger':'200k · width 256','broader_support':'200k · broader support'}
    mode_labels = {'fixed':'Fixed geometry','refresh_original':'Refresh original anchors','refresh_current':'Refresh current anchors'}
    colors = ['#597789','#b88b40','#288878']
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
    fig,axes = plt.subplots(1,3,figsize=(13.5,4.5),constrained_layout=True)
    for ax,key,title in zip(axes,
            ['catalog_expected_excess_nll','gradient_cosine','gradient_style_fraction'],
            ['Held-out preference error above oracle ↓','Gradient alignment with truth ↑','Gradient energy in irrelevant style ↓']):
        names = list(protocol['reward_recipes'])
        ax.bar(range(len(names)),[reward_lookup[n][key+'_mean'] for n in names],
               yerr=[reward_lookup[n][key+'_std'] for n in names],capsize=3,
               color=['#a0adb5','#80929f','#597789','#b88b40','#288878'])
        ax.set_xticks(range(len(names)),[labels[n].replace(' · ','\n') for n in names],rotation=20,ha='right')
        ax.set_title(title,fontsize=10)
        if key=='gradient_cosine':
            ax.set_ylim(0.7,1.01)
        ax.grid(axis='y',alpha=.15)
    fig.suptitle('Reward audits: held-out contexts; gradients at actual teacher/student outputs\nThree seeds, mean ± seed SD; truth used only for these audits',fontsize=12)
    fig.savefig(root/'reward_quality.png',dpi=170)
    plt.close(fig)
    fig,axes = plt.subplots(1,2,figsize=(12,4.8),constrained_layout=True)
    for ax,key,title in zip(axes,['normalized_teacher_error','normalized_preservation_error'],
                           ['Teacher content mismatch ↓','Unwanted style mismatch ↓']):
        x = np.arange(len(protocol['adapt_rewards']))
        for index,mode in enumerate(protocol['modes']):
            rows = [lookup[name+'__'+mode] for name in protocol['adapt_rewards']]
            ax.bar(x+(index-1)*.25,[row[key+'_mean'] for row in rows],width=.24,
                   yerr=[row[key+'_std'] for row in rows],capsize=3,label=mode_labels[mode],color=colors[index])
        ax.set_xticks(x,[labels[name].replace(' · ','\n') for name in protocol['adapt_rewards']])
        ax.set_title(title)
        ax.set_ylabel('Normalized squared distribution error')
        ax.grid(axis='y',alpha=.15)
    axes[0].legend(fontsize=8)
    fig.suptitle('Fixed versus refreshed geometry: 1,200 updates, preservation weight 0.1\nThree matched seeds; refreshing every 200 updates; original student remains the reference',fontsize=12)
    fig.savefig(root/'refresh_comparison.png',dpi=170)
    plt.close(fig)

    def value(table,name,key,digits=4,scale=1):
        row = table[name]
        return f"{scale*row[key+'_mean']:.{digits}f} ± {scale*row[key+'_std']:.{digits}f}"

    lines = ['# Reward quality and adaptive geometry', '',
        f"Completed {len(raw)+len(student_raw)} adaptation endpoints and {len(reward_raw)} reward fits across {len(seeds)} seeds, locally. "
        'The main factorial design was specified before running it; the student-only supplement is an exploratory follow-up '
        'added during the study. No conditions are omitted. Values below are mean ± sample SD across seeds, not confidence intervals. '
        'The smoke run is excluded.', '',
        '## Readout', '',
        'Broader reward training gives held-out generator-gradient cosine '
        +value(reward_lookup,'broader_support','gradient_cosine')+' versus '
        +value(reward_lookup,'baseline','gradient_cosine')+' for the baseline. Irrelevant-style gradient energy is '
        +value(reward_lookup,'broader_support','gradient_style_fraction',2,100)+'% versus '
        +value(reward_lookup,'baseline','gradient_style_fraction',2,100)+'%. '
        'The detailed data and capacity controls below distinguish this from simply training longer.', '',
        'With the broader-support reward, refreshing the teacher/current mixture changes teacher mismatch from '
        +value(lookup,'broader_support__fixed','normalized_teacher_error')+' to '
        +value(lookup,'broader_support__refresh_current','normalized_teacher_error')+'. Style mismatch changes from '
        +value(lookup,'broader_support__fixed','normalized_preservation_error')+' to '
        +value(lookup,'broader_support__refresh_current','normalized_preservation_error')+'. '
        'See the paired-difference table for effects within each seed, and the student-only supplement for the literal '
        'current-student expectation.', '',
        'The main benefit of better reward training is improved preservation: with fixed geometry, style mismatch changes from '
        +value(lookup,'baseline__fixed','normalized_preservation_error')+' to '
        +value(lookup,'broader_support__fixed','normalized_preservation_error')+'. Teacher-content mismatch changes only from '
        +value(lookup,'baseline__fixed','normalized_teacher_error')+' to '
        +value(lookup,'broader_support__fixed','normalized_teacher_error')+'. '
        'Thus the stronger reward does not by itself solve content-distribution matching. Conditional content variance with '
        'the stronger reward and fixed geometry is '
        +value(lookup,'broader_support__fixed','content_variance_ratio_to_teacher',1,100)+'% of the teacher’s.', '',
        '## What changed', '',
        'The fixed condition follows the proposal’s frozen-geometry design. The adaptive condition is an explicit extension: '
        'at updates 200, 400, 600, 800 and 1,000, generate fresh outputs from the current student on the 64 training contexts. '
        'Each context contributes 64 current-student samples plus the same 64 fixed teacher anchors. '
        'Recompute reward gradients, the global second moment, its top-two subspace, and every context’s projected metric. '
        'The reward is frozen. Stop gradients through sampling these anchors and through the geometry update. '
        'Optimize the unchanged Sinkhorn divergence plus the unchanged complement penalty between refreshes.', '',
        r'$$g(x,c)=\nabla_x r_\phi(x,c),\qquad H_t=\frac1{|C|}\sum_c\mathbb E_{x\sim q_t(\cdot|c)}[gg^\top],\qquad q_t=\tfrac12p_T+\tfrac12p_{\theta_t}.$$', '',
        r'$$U_t=\operatorname{TopEig}_k(H_t),\qquad H_{c,t}=\mathbb E_{q_t(\cdot|c)}[(U_t^\top g)(U_t^\top g)^\top].$$', '',
        'The OT ground cost remains $(U_t^T(x-y))^T H_{c,t}(U_t^T(x-y))/k$. '
        r'The penalty remains $\lambda\| (I-U_tU_t^T)(x_\theta(c,z)-x_0(c,z))\|^2$, with paired initial noise. '
        'The reference generator $x_0$ is always the ORIGINAL student. Updating $U_t$ changes which directions are protected; '
        'projector movement is logged. The teacher target bank, optimizer, initialization, diffusion sampler, batches, '
        'penalty weight and refresh noise streams are matched across conditions.', '',
        'The refresh-original control redraws the student half from the frozen original student. It isolates finite-anchor '
        'resampling from following the adapted distribution. The teacher half stays fixed in both refresh branches. '
        'This study evaluates a teacher/current mixture, not a pure-current-student expectation.', '',
        'For the true synthetic reward, $g^*(x,c)=Ac$ is independent of $x$. Consequently its exact geometry would not change '
        'under any anchor-distribution refresh. Any benefit here comes from the learned nonlinear reward’s input dependence, '
        'rather than a changing ground-truth preference subspace. Conditional true geometry remains rank one.', '',
        '## Reward training and independent quality audit', '',
        'Baseline: width 128, 20,000 comparisons, at most 1,600 updates. Longer-training control: the same data and initialization, '
        'at most 6,400 updates. More-data control: width 128, 200,000 comparisons, 6,400 updates. Larger: width 256 with the same '
        '200,000 pairs and update budget. The MLP receives only concatenated raw item/context features; no true basis, matrix, '
        'gradient, prototype coordinates or ideal target is supplied to its optimizer.', '',
        'Broader-support training uses width 256, 200,000 comparisons and 6,400 updates, with 1,024 training contexts instead of 64 '
        'and isotropic item noise 0.5 instead of 0.12. This is a joint context/support intervention; this study does not isolate '
        'those two contributions. Preference labels are sampled AFTER perturbing the items. The true matrix is used only by '
        'the synthetic labeling oracle and evaluation, as in all previous synthetic comparisons. The teacher and student '
        'pretraining data and checkpoints are unchanged.', '',
        'Every checkpoint is selected by minimum observed Bradley–Terry comparison NLL on the same 16 validation contexts. '
        'All reward heads are then audited on 32 separate test contexts, including broader feature support and actual generated '
        'outputs. True-gradient audits do not select reward checkpoints. Architectures, ranks and adaptation settings '
        'in the main factorial design are fixed in its config before running it. '
        'The comparison labels are stochastic, so perfect observed accuracy is not a suitable criterion. Expected excess NLL '
        'is the average Bernoulli KL from true comparison probabilities to predicted probabilities; zero is optimal.', '',
        'Catalog recipes use nested prefixes of one shared 200,000-pair pool. Its features differ from the earlier 80,000-pair '
        'pool because of RNG consumption, so the baseline was refitted. Comparisons inside this study remain matched.', '',
        '| Reward | Test NLL | Excess expected NLL ↓ | Gradient cosine ↑ | Irrelevant gradient energy ↓ | True-subspace recall ↑ |',
        '|---|---:|---:|---:|---:|---:|']
    for name in protocol['reward_recipes']:
        lines.append('| '+labels[name]+' | '+' | '.join(value(reward_lookup,name,key) for key in
            ['catalog_nll','catalog_expected_excess_nll','gradient_cosine','gradient_style_fraction','subspace_recall'])+' |')
    lines += ['', 'Gradient quantities above are measured at held-out original-student and teacher outputs. '
        'The CSVs additionally report relative gradient MSE, probability RMSE, oracle comparison accuracy, wider-support '
        'prediction error, selected checkpoints, parameter counts and training time. Each adapted model also has a gradient '
        'and comparison audit on its own held-out outputs.', '',
        f"![Reward quality]({root.resolve()/'reward_quality.png'})", '',
        '## Adaptation outcomes', '',
        'Teacher mismatch is conditional sliced-Wasserstein squared distance in the true preference subspace, normalized '
        'by the original-student/teacher mismatch. Original student = 1; teacher reference = 0. Style mismatch is the analogous '
        'distance to the original student in the true null space; original = 0, teacher = 1. Lower is better for both. '
        'Each condition uses 256 samples per held-out context and 256 projection directions. These oracle factors are evaluation only.', '',
        '| Reward | Geometry | Teacher mismatch ↓ | Style mismatch ↓ | Teacher utility gap closed | Content variance / teacher |',
        '|---|---|---:|---:|---:|---:|']
    for reward in protocol['adapt_rewards']:
        for mode in protocol['modes']:
            name = reward+'__'+mode
            lines.append('| '+labels[reward]+' | '+mode_labels[mode]+' | '+' | '.join(value(lookup,name,key) for key in
                ['normalized_teacher_error','normalized_preservation_error','teacher_gap_closed','content_variance_ratio_to_teacher'])+' |')
    lines += ['', f"![Adaptation comparison]({root.resolve()/'refresh_comparison.png'})", '',
        '## Paired effects of refreshing', '',
        'These differences subtract fixed geometry WITH THE SAME reward and seed. Negative means improvement. '
        'The across-seed SD of the differences is more informative here than comparing the spread of unrelated absolute scores.', '',
        '| Reward | Refresh source | Δ teacher mismatch | Δ style mismatch | Teacher deltas by seed |',
        '|---|---|---:|---:|---|']
    for row in paired:
        lines.append(f"| {labels[row['reward']]} | {mode_labels[row['mode']]} | "
            f"{row['normalized_teacher_error_mean']:+.5f} ± {row['normalized_teacher_error_std']:.5f} | "
            f"{row['normalized_preservation_error_mean']:+.5f} ± {row['normalized_preservation_error_std']:.5f} | "
            +', '.join(f'{v:+.5f}' for v in row['content_deltas_by_seed'])+' |')
    if student_summary:
        student_lookup = {row['name']:row for row in student_summary}
        lines += ['', '## Expectation under the current student only', '',
            'An exploratory six-run supplement, added after the initial reward audits, uses the broader-support reward '
            'and 128 student anchors per training context, '
            'with no teacher anchors in the geometry estimator. Both conditions start with the same geometry from the '
            'original student. One freezes it; the other replaces all 128 anchors with current-student samples every '
            '200 updates. The teacher still supplies the OT target distribution. This directly tests '
            r'$H_t=E_{c,x\sim p_{\theta_t}(\cdot|c)}[gg^T]$. It also changes the proposal’s anchor mixture. '
            'The fixed-student condition separates that change from the effect of refreshing.', '',
            '| Student-only geometry | Teacher mismatch ↓ | Style mismatch ↓ | Teacher utility gap closed |',
            '|---|---:|---:|---:|']
        for name in student_lookup:
            lines.append('| '+name+' | '+' | '.join(value(student_lookup,name,key) for key in
                ['normalized_teacher_error','normalized_preservation_error','teacher_gap_closed'])+' |')
        student_deltas = []
        for run in student_runs:
            a,b = run['results']
            student_deltas.append(b['metrics']['normalized_teacher_error']-a['metrics']['normalized_teacher_error'])
        lines += ['', 'Paired teacher-mismatch changes from student-only refresh, by seed: '
                  +', '.join(f'{v:+.5f}' for v in student_deltas)+'. Negative is better.', '']
    lines += ['', '## Limits and reproducibility', '',
        'Three low-dimensional seeds are a diagnostic study, not statistical evidence of superiority on real diffusion models. '
        'Refreshing cannot repair an inaccurate reward by itself. A larger network may fit observed preferences while still '
        'having poor gradients. Broader-support training adds useful information about the ambient feature space; success '
        'there would not demonstrate that capacity alone solved the problem. The reward is not retrained online in this study.', '',
        'Refreshing changes both the conditional metric and the global projector. This study does not separately '
        'identify their effects. It is an alternating update with a changing objective, so training losses on either '
        'side of a refresh are not directly comparable. Evaluation always uses the same true coordinates and references.', '',
        'The comparison keeps the penalty coefficient and Sinkhorn regularization fixed. Reward calibration can change the '
        'magnitude of H, so reward-quality comparisons also change the effective relative strength of OT and preservation. '
        'Per-condition H traces and projector shifts are retained. Refresh effects within a fixed reward are the cleaner comparison.', '',
        'These experiments isolate reward and geometry choices. The earlier Diffusion-DPO benchmark used 20,000 comparisons; '
        'its scores should not be treated as an equal-data comparison against the new 200,000-comparison reward recipes.', '',
        'The original teacher/student diffusion generators still have finite-capacity approximation errors. The true linear '
        'utility remains unbounded off the catalog. Neither refreshing nor better reward accuracy removes those limitations. '
        'Content variance, prototype distance, paired true-null drift and an independent-original-sample preservation metric '
        'are retained to detect misleading utility or style-frequency improvements.', '',
        f"Peak memory: {max(run['peak_rss_mib'] for run in all_runs):.1f} MiB per process. "
        f"Sum of measured process runtimes: {sum(run['wall_seconds'] for run in all_runs)/60:.1f} minutes, excluding existing generator pretraining. "
        'No VM was used. Teacher, original student and reward checkpoints are hashed and verified frozen during adaptation.', '',
        '```bash',
        'bash scripts/python.sh -m unittest discover -s tests -v',
        'for seed in 0 1 2; do',
        '  bash scripts/python.sh -m synthetic.adaptive --seed "$seed"',
        '  bash scripts/python.sh -m synthetic.adaptive_student --seed "$seed"',
        'done',
        'bash scripts/python.sh -m synthetic.adaptive_report',
        '```', '',
        'The config is `configs/adaptive.json`; implementation is `synthetic/adaptive.py`. '
        'Each seed retains its locked protocol, data hashes, reward checkpoints, audits, diffusion checkpoints, '
        'final geometries, optimization traces and five refresh records per refreshed condition. '
        'Raw records are in `metrics.csv` and `reward_metrics.csv`; paired seed effects are in `paired_differences.csv`.', '']
    (root/'RESULTS.md').write_text('\n'.join(lines))
    print(root/'RESULTS.md')


if __name__=='__main__':
    main()
