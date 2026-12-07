"""Recompute the reported development metrics from the bundled observations on CPU."""

import argparse
import csv
import gzip
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from external.summarize import MODELS, pair


def check(label, actual, expected):
    np.testing.assert_allclose(actual, expected, rtol=1e-9, atol=1e-12, err_msg=label)


def check_summary(actual, expected):
    for key, value in actual.items():
        if isinstance(value, dict):
            check_summary(value, expected[key])
        elif value is None:
            if expected[key] is not None:
                raise ValueError(f'Unexpected value for {key}')
        else:
            check(key, value, expected[key])


def verify_external(data):
    summary = json.loads((data / 'external-summary.json').read_text())
    rows = sorted(
        (json.loads(line) for line in (data / 'scores-per-seed.jsonl').read_text().splitlines()),
        key=lambda row: (row['prompt_id'], row['seed_index']),
    )
    ids = summary['eligible_prompt_ids']
    expected = [(pid, seed) for pid in ids for seed in range(1, 5)]
    if (
        len(set(ids)) != 187
        or len(rows) != 748
        or len({r['seed'] for r in rows}) != len(rows)
        or [(r['prompt_id'], r['seed_index']) for r in rows] != expected
    ):
        raise ValueError('External scores must contain four matched seeds for each eligible prompt')
    draws = np.random.default_rng(329).integers(0, len(ids), size=(10000, len(ids)))
    for model in MODELS:
        check_summary(pair(rows, model, 'sd15', draws), summary['models_vs_original_sd15'][model])
    for key, left, right in [
        ('original_ot_minus_matched_dpo', 'ot', 'dpo-last2'),
        ('original_ot_minus_all_steps_dpo', 'ot', 'dpo-all10'),
        ('high_lr_minus_original_ot', 'ot-lr2e5', 'ot'),
    ]:
        check_summary(pair(rows, left, right, draws), summary['head_to_head'][key])
    return {(r['prompt_id'], r['seed']) for r in rows}


def verify_checkpoints(data, external_pairs):
    observations = defaultdict(list)
    with gzip.open(data / 'checkpoint-observations.jsonl.gz', 'rt') as stream:
        for line in stream:
            row = json.loads(line)
            observations[row['method'], row['update']].append(row)
    with (data / 'pickscore-checkpoints.csv').open(newline='') as stream:
        records = list(csv.DictReader(stream))
    if len(records) != 21 or set(observations) != {(r['method'], int(r['update'])) for r in records}:
        raise ValueError('Checkpoint observations and the checkpoint table disagree')
    draws = np.random.default_rng(329).integers(0, 200, size=(2000, 200))
    reference = None
    for record in records:
        key = record['method'], int(record['update'])
        rows = sorted(observations[key], key=lambda r: r['prompt_id'])
        if (
            len({r['prompt_id'] for r in rows}) != 200
            or len(rows) != 200
            or any(len(r['samples']) != 4 for r in rows)
        ):
            raise ValueError(f'Incomplete paired observations for {key}')
        base = {(r['prompt_id'], s['seed']): s['original_pickscore'] for r in rows for s in r['samples']}
        if (
            len(base) != 800
            or not external_pairs <= base.keys()
            or (reference is not None and base != reference)
        ):
            raise ValueError(f'Original model scores or paired seeds differ for {key}')
        reference = base
        gains = np.array(
            [[s['adapted_pickscore'] - s['original_pickscore'] for s in r['samples']] for r in rows]
        )
        metrics = {
            name: np.array([r[name] for r in rows])
            for name in (
                'preservation_squared',
                'full_feature_drift_squared',
                'paired_pixel_mse',
                'original_pickscore',
            )
        }
        metrics['pickscore_gain'] = gains.mean(axis=1)
        metrics['pickscore_win_fraction'] = ((gains > 0) + 0.5 * (gains == 0)).mean(axis=1)
        for name, values in metrics.items():
            ci = np.quantile(values[draws].mean(axis=1), [0.025, 0.975])
            check(
                f'{key} {name}',
                [values.mean(), *ci],
                [float(record[name + suffix]) for suffix in ('', '_ci95_low', '_ci95_high')],
            )


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        '--data-dir', type=Path, default=Path(__file__).resolve().parents[2] / 'results/diffusion-512'
    )
    data = parser.parse_args().data_dir
    verify_checkpoints(data, verify_external(data))
    print('Verified 21 checkpoint rows, 5 external comparisons, and 3 head-to-head comparisons.')
