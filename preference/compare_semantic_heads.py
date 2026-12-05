"""Paired comparisons of frozen trained heads using downloaded analysis arrays."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from semantic_statistics import grouped
from semantic_uncertainty import bounds, cluster_accuracy, weights


def correlation_draws(x, y, ids, draws=2500):
    """Equal-prompt Pearson correlations with identical resamples across heads."""
    moments = grouped(np.stack([x, np.broadcast_to(y[:, None], x.shape), x*x,
        np.broadcast_to(y[:, None]**2, x.shape), x*y[:, None]], axis=-1), ids)
    def corr(z):
        denominator = np.sqrt(np.maximum(z[..., 2]-z[..., 0]**2, 0)
                              * np.maximum(z[..., 3]-z[..., 1]**2, 0))
        if np.any(denominator <= 1e-15):
            raise ValueError('Undefined correlation: constant variable in a resample')
        return (z[..., 4]-z[..., 0]*z[..., 1])/denominator
    boot = (weights(len(moments), draws) @ moments.reshape(len(moments), -1))
    return corr(moments.mean(0)), corr(boot.reshape(draws, *moments.shape[1:]))


def paired_contrasts(points, boots, pairs):
    point = np.stack([points[b]-points[a] for a, b in pairs])
    boot = np.stack([boots[b]-boots[a] for a, b in pairs], axis=1)
    se = boot.std(0, ddof=1)
    standardized = np.divide(abs(boot-point), se, out=np.zeros_like(boot), where=se>1e-12)
    critical = float(np.quantile(standardized.reshape(len(boot), -1).max(1), .95))
    simultaneous = np.clip(np.stack([point-critical*se, point+critical*se], axis=-1), -2, 2)
    return point, boot, simultaneous, critical


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args(); args.out.mkdir(parents=True, exist_ok=True)
    read = lambda name: json.loads((args.run/name).read_text())
    heads = read('checkpoints.json'); names = read('associations.json')['concepts']
    rows = [json.loads(line) for line in (args.run/'validation-rows.jsonl').read_text().splitlines()]
    d = np.load(args.run/'image-scores.npz'); ids = d['prompt_ids']
    held = ~np.array([row['explanation_fit'] for row in rows])
    x = d['semantic'][:, 0]-d['semantic'][:, 1]
    native = d['native'][:, 0]-d['native'][:, 1]
    margin = d['scores'][:, :, 0]-d['scores'][:, :, 1]
    learned = margin-native[:, None]*np.array([h['native_weight'] for h in heads])
    correct = np.where(margin==0, .5, (margin>0)==d['labels'][:, None])
    _, _, accuracy_boot = cluster_accuracy(correct, ids)
    points, boots = zip(*(correlation_draws(x[held], learned[held, i], ids[held]) for i in range(3)))
    pairs = [(0, 1), (0, 2), (1, 2)]
    point, boot, simultaneous, critical = paired_contrasts(points, boots, pairs)
    family_x = np.load(args.run/'paraphrase-image-scores.npz')['semantic']
    family_x = family_x[:, 0]-family_x[:, 1]
    # Family-specific point estimates are a descriptive check, not independent samples.
    family_correlations = np.array([[correlation_draws(family_x[held, f], learned[held, i],
        ids[held], draws=2)[0] for i in range(3)] for f in range(3)])
    result = dict(concepts=names, heads=heads, draws=2500, seed=733,
        scope='Exploratory selected checkpoints. Accuracy uses all 1472 validation prompts; correlations use 442 explanatory evaluation prompts. Whole prompts resampled jointly across heads. Correlation bands approximately simultaneous over all 120 concept-by-model-pair contrasts; accuracy intervals pointwise. Concept bank and models fixed. Wording sign checks use only 3 authored families.',
        correlation_max_standardized_critical=critical, comparisons=[],
        sources={name: hashlib.sha256((args.run/name).read_bytes()).hexdigest() for name in
            ['image-scores.npz', 'paraphrase-image-scores.npz', 'checkpoints.json', 'validation-rows.jsonl']})
    labels = ['Continuation', 'Scratch', 'Regularized']
    table = ''
    for index, (a, b) in enumerate(pairs):
        accuracy = bounds(correct[:, b].mean()-correct[:, a].mean(), accuracy_boot[:, b]-accuracy_boot[:, a])
        delta = bounds(point[index], boot[:, index]); delta['simultaneous_ci95'] = simultaneous[index].tolist()
        family_delta = family_correlations[:, b]-family_correlations[:, a]
        stable_sign = np.all(family_delta*point[index]>0, axis=0)
        significant = (simultaneous[index, :, 0]>0)|(simultaneous[index, :, 1]<0)
        disagreement = np.sign(margin[:, a]) != np.sign(margin[:, b])
        result['comparisons'].append(dict(a=heads[a]['name'], b=heads[b]['name'], direction='b minus a',
            pair_accuracy_difference=accuracy, choice_disagreements=int(disagreement.sum()),
            b_correct_a_wrong=int(((correct[:, b]==1)&(correct[:, a]==0)).sum()),
            a_correct_b_wrong=int(((correct[:, a]==1)&(correct[:, b]==0)).sum()),
            learned_correlation_difference=delta, wording_family_correlation_differences=family_delta.tolist(),
            same_difference_sign_all_wordings=stable_sign.tolist(),
            simultaneous_nonzero_concepts=[n for n, s in zip(names, significant) if s]))
        lo, hi = np.array(accuracy['ci95'])*100
        table += f'<tr><td>{labels[b]} − {labels[a]}</td><td>{accuracy["estimate"]*100:+.2f} [{lo:+.2f}, {hi:+.2f}]</td><td>{disagreement.sum()} / 6000</td><td>{significant.sum()} / 40</td></tr>'
    (args.out/'comparison.json').write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')

    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 3, figsize=(17, 6))
    for j, ((a, b), ax) in enumerate(zip(pairs, axes)):
        order = np.argsort(abs(point[j]))[-8:]
        ci = simultaneous[j, order]
        ax.hlines(range(8), ci[:, 0], ci[:, 1], color='#8291a4', lw=2)
        ax.scatter(point[j, order], range(8), color='#187f78', zorder=3)
        ax.axvline(0, color='#555', lw=.8)
        ax.set_yticks(range(8), [n.replace('_', ' ') for n in np.array(names)[order]], fontsize=9)
        ax.set_title(f'{labels[b]} − {labels[a]}')
        ax.set_xlabel('Difference in learned-branch correlation')
        ax.grid(axis='x', alpha=.15)
    fig.suptitle('Where the trained reward heads differ', fontsize=16)
    fig.text(.02, .025, 'Largest eight differences per comparison. Approx. simultaneous 95% bands across all 120 contrasts; fixed concept bank and checkpoints.', fontsize=10)
    fig.tight_layout(rect=[0, .07, 1, .94])
    fig.savefig(args.out/'comparison.png', dpi=160); fig.savefig(args.out/'comparison.pdf'); plt.close(fig)
    section = f'''<section id="trained-comparison"><h2>Direct comparison of trained reward models</h2>
<p>All three are actual trained checkpoints, evaluated on the same image pairs. Accuracy contrasts below are paired percentage-point differences, with 95% whole-prompt bootstrap intervals.</p>
<table><tr><th>Comparison</th><th>Accuracy difference (pp)</th><th>Different choices</th><th>Nonzero semantic differences*</th></tr>{table}</table>
<p>*Learned-branch concept-correlation differences on 442 explanatory evaluation prompts, using approximate simultaneous 95% bands across all 120 comparisons. This subtracts correlations, not raw reward scores, because reward scales differ. These are associations with unvalidated proxies, not causal attribute preferences.</p>
<img src="head-comparison/comparison.png" alt="Paired semantic correlation contrasts between trained heads">
<p>These checks condition on the same concept bank and selected checkpoints. Wording-family sign checks and all 40 concepts are saved in <a href="head-comparison/comparison.json">the numerical comparison</a>. Three wordings cannot establish language robustness. Validation was already used for checkpoint selection.</p>
<p><b>Next experiments:</b> independently validate the strongest concept readouts on labeled image examples; expand independent wordings for unstable concepts; then test matched image edits under each prompt and measure paired reward changes. Keep a new prompt-disjoint test set untouched until the design is frozen. A teacher–student claim additionally needs teacher image scores on these same pairs, and aligned representations if attributing feature differences.</p></section>'''
    (args.out/'report-section.html').write_text(section)
    print(json.dumps([{k:v for k,v in c.items() if k in ['a','b','pair_accuracy_difference','choice_disagreements','simultaneous_nonzero_concepts']} for c in result['comparisons']], indent=2))


if __name__ == '__main__':
    main()
