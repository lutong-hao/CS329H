"""Pair completed method evaluations after verifying their shared evaluation contract.

This CPU-only command does not regenerate images. Both evaluations must have
finished using the same data, geometry, sampler, scorer, prompts and seeds.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

from .matched_evaluation import compare_records, digest, read_rows


def evaluation_directory(path):
    path = Path(path).resolve()
    if not (path / 'evaluation-contract.json').exists() and (path / 'matched-evaluation').is_dir():
        path = path / 'matched-evaluation'
    return path


def completed_evaluation(path):
    root = evaluation_directory(path)
    status = json.loads((root / 'status.json').read_text())
    if status.get('status') != 'complete':
        raise ValueError(f'Evaluation is not complete: {root}')
    contract = json.loads((root / 'evaluation-contract.json').read_text())
    report = json.loads((root / 'evaluation-report.json').read_text())
    records = read_rows(root / 'evaluation.jsonl')
    if (len(records) != contract['heldout_prompts']
            or report['heldout_prompts'] != contract['heldout_prompts']
            or report['samples_per_prompt'] != contract['samples_per_prompt']
            or any(len(row['samples']) != contract['samples_per_prompt'] for row in records)):
        raise ValueError('Evaluation rows/report differ from the recorded prompt/sample counts')
    return root, contract, records


def frozen_hashes(contract):
    source = Path(contract['source'])
    selected = {}
    for name in ('data/comparisons.jsonl', 'geometry.pt', 'comparison-features.pt', 'train-prompts.jsonl'):
        path = source / name
        expected = contract['source_sha256'].get(str(path))
        if expected is None or digest(path) != expected:
            raise ValueError(f'Evaluation frozen source is missing or changed: {name}')
        selected[name] = expected
    return selected


def compare_evaluations(current, previous, baseline_tolerance=1e-3):
    if not math.isfinite(baseline_tolerance) or baseline_tolerance < 0:
        raise ValueError('Baseline tolerance must be finite and nonnegative')
    current_root, current_contract, current_records = completed_evaluation(current)
    source_root, source_contract, source_records = completed_evaluation(previous)
    if current_root == source_root:
        raise ValueError('Choose two different completed method evaluations')
    keys = ('heldout_prompts', 'samples_per_prompt', 'generation', 'numerical_policy_version',
            'sampler', 'noise_seed_namespace', 'noise_generation', 'vae_precision',
            'transport_epsilon', 'scorer', 'preprocess', 'evaluation_implementation')
    for key in keys:
        # Historical non-strict runs predate the numerical-policy field.
        if key != 'numerical_policy_version' and (key not in current_contract or key not in source_contract):
            raise ValueError(f'Missing evaluation contract setting: {key}')
        if current_contract.get(key) != source_contract.get(key):
            raise ValueError(f'Evaluation contracts differ: {key}')
    current_hashes, source_hashes = frozen_hashes(current_contract), frozen_hashes(source_contract)
    if current_hashes != source_hashes:
        raise ValueError('Evaluation data, geometry, feature bank or training prompts differ')
    result = compare_records(current_records, source_records, baseline_tolerance)
    if not result['original_scores_within_tolerance']:
        raise ValueError('Original baseline scores differ beyond tolerance; method comparison not published')
    result.update(status='complete', current_evaluation=str(current_root),
                  source_evaluation=str(source_root), verified_contract_settings=list(keys),
                  shared_frozen_sha256=current_hashes,
                  current_evaluation_sha256=digest(current_root / 'evaluation.jsonl'),
                  source_evaluation_sha256=digest(source_root / 'evaluation.jsonl'),
                  current_contract_sha256=digest(current_root / 'evaluation-contract.json'),
                  source_contract_sha256=digest(source_root / 'evaluation-contract.json'))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--current', type=Path, required=True,
                        help='Current evaluation directory (or DPO run containing matched-evaluation)')
    parser.add_argument('--source', type=Path, required=True,
                        help='Completed reference-method evaluation directory')
    parser.add_argument('--output', type=Path, required=True, help='Fresh JSON result filename')
    parser.add_argument('--baseline-tolerance', type=float, default=1e-3)
    args = parser.parse_args()
    result = compare_evaluations(args.current, args.source, args.baseline_tolerance)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('x') as stream:
        stream.write(json.dumps(result, indent=2, allow_nan=False) + '\n')
    print(json.dumps({key: result[key] for key in (
        'status', 'prompts', 'original_score_max_abs_difference',
        'adapted_pickscore_difference_current_minus_source')}, indent=2))


if __name__ == '__main__':
    main()
