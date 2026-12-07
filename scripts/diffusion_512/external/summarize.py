"""Summarize HPSv3 and PickScore on identical images, resampling whole prompts."""

import argparse
import json
from pathlib import Path
import os
import numpy as np

MODELS = ('ot', 'ot-lr2e5', 'ot-pres002', 'dpo-last2', 'dpo-all10')
METRICS = ('hpsv3', 'pickscore_png', 'pickscore_raw')


def load(p):
    return json.loads(p.read_text())


def write(p, obj):
    tmp = p.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False) + '\n')
    os.replace(tmp, p)


def interval(v, draw):
    per_prompt = v.mean(axis=1)
    low, high = np.quantile(per_prompt[draw].mean(axis=1), [0.025, 0.975])
    return dict(mean=float(per_prompt.mean()), ci95=[float(low), float(high)])


def pair(rows, left, right, draw):
    gains = {
        metric: np.array([r['models'][left][metric] - r['models'][right][metric] for r in rows]).reshape(
            -1, 4
        )
        for metric in METRICS
    }
    result = {}
    for metric, diff in gains.items():
        result[metric] = dict(
            gain=interval(diff, draw),
            win_fraction=interval((diff > 0) + 0.5 * (diff == 0), draw),
            wins=int(np.sum(diff > 0)),
            ties=int(np.sum(diff == 0)),
            losses=int(np.sum(diff < 0)),
        )
    h, p = gains['hpsv3'], gains['pickscore_png']
    nonzero = (h != 0) & (p != 0)
    result['same_winner_when_both_decisive'] = dict(
        agreed=int(np.sum((np.sign(h) == np.sign(p)) & nonzero)),
        decisive=int(np.sum(nonzero)),
        fraction=float(np.mean(np.sign(h[nonzero]) == np.sign(p[nonzero]))) if nonzero.any() else None,
    )
    return result


def main(root):
    provenance = load(root / 'hpsv3-complete.json')
    assert provenance['status'] == 'complete' and provenance['pairs'] == 748
    rows = sorted(
        (load(p) for p in (root / 'hps-samples').glob('*.json')),
        key=lambda r: (r['prompt_id'], r['seed_index']),
    )
    assert len(rows) == 748 and len({r['seed'] for r in rows}) == 748
    ids = sorted({r['prompt_id'] for r in rows})
    assert len(ids) == 187
    assert [(r['prompt_id'], r['seed_index']) for r in rows] == [
        (p, s) for p in ids for s in range(1, 5)
    ]
    assert all(set(r['models']) == set(MODELS) | {'sd15'} for r in rows)
    draws = np.random.default_rng(329).integers(0, len(ids), size=(10000, len(ids)))
    results = {m: pair(rows, m, 'sd15', draws) for m in MODELS}
    direct = {
        k: pair(rows, a, b, draws)
        for k, a, b in [
            ('original_ot_minus_matched_dpo', 'ot', 'dpo-last2'),
            ('original_ot_minus_all_steps_dpo', 'ot', 'dpo-all10'),
            ('high_lr_minus_original_ot', 'ot-lr2e5', 'ot'),
        ]
    }
    exclusions = load(root / 'bank-0.json')['excluded_ids']
    report = dict(
        update=150,
        prompts=len(ids),
        seeds_per_prompt=4,
        pairs=len(rows),
        excluded_prompt_ids=exclusions,
        eligible_prompt_ids=ids,
        models_vs_original_sd15=results,
        head_to_head=direct,
        inference=provenance,
        numeric_checks=load(root / 'hpsv3-smoke.json'),
        bootstrap=dict(
            replicates=10000,
            unit='held-out prompt, retaining its four seeds',
            seed=329,
            interval='95% percentile, unadjusted for multiple contrasts',
        ),
        image_comparison='HPSv3 and pickscore_png score identical 512px RGB PNGs. pickscore_raw is the original floating-point sampler path. Positive gain favors the adapted model; ties count half in win fractions.',
    )
    tmp = root / 'scores-per-seed.tmp'
    with tmp.open('w') as f:
        for r in rows:
            f.write(
                json.dumps(
                    {k: r[k] for k in ('prompt_id', 'seed_index', 'seed', 'models')}, allow_nan=False
                )
                + '\n'
            )
    os.replace(tmp, root / 'scores-per-seed.jsonl')
    write(root / 'external-summary.json', report)
    print(
        json.dumps(
            {
                m: {
                    e: {
                        'gain': results[m][e]['gain'],
                        'win': results[m][e]['win_fraction']['mean'],
                        'ties': results[m][e]['ties'],
                    }
                    for e in ('hpsv3', 'pickscore_png')
                }
                for m in MODELS
            },
            indent=2,
        )
    )


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', type=Path, default=Path(__file__).resolve().parent)
    main(parser.parse_args().run_dir.resolve())
