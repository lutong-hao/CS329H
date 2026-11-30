"""Evaluate a local SD1.5 adapter with an existing pilot's exact evaluation path.

No image, feature-bank or model-cache copies are made. Outputs go to a fresh
directory. Evaluation uses experiment.evaluate itself, not a second sampler.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import re
import time

from .config import Config, fingerprint, protocol, read_prompts, write_json


def digest(path):
    value = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            value.update(block)
    return value.hexdigest()


def read_rows(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def compare_records(current, previous, baseline_tolerance=1e-3):
    """Pair methods by prompt and seed; disclose any changed base-model numerics."""
    from .experiment import mean_ci
    if len(current) < 2 or len(current) != len(previous):
        raise ValueError('Method evaluations must have the same prompt count (at least two)')
    if len({row['prompt_id'] for row in current}) != len(current):
        raise ValueError('Duplicate evaluation prompt IDs')
    deltas, original_errors = [], []
    for actual, reference in zip(current, previous):
        if actual['prompt_id'] != reference['prompt_id']:
            raise ValueError('Evaluation prompt IDs or order differ')
        aa, bb = actual['samples'], reference['samples']
        if len(aa) != len(bb) or not aa:
            raise ValueError('Evaluation sample counts differ')
        for a, b in zip(aa, bb):
            if a['seed'] != b['seed']:
                raise ValueError('Evaluation sample seeds differ')
            values = [a[k] for k in ('original_pickscore', 'adapted_pickscore')]
            values += [b[k] for k in ('original_pickscore', 'adapted_pickscore')]
            if not all(math.isfinite(v) for v in values):
                raise ValueError('Non-finite paired scores')
            original_errors.append(abs(a['original_pickscore'] - b['original_pickscore']))
        deltas.append(sum(a['adapted_pickscore'] - b['adapted_pickscore']
                          for a, b in zip(aa, bb)) / len(aa))
    return {
        'prompts': len(current), 'identical_prompt_ids_and_sample_seeds': True,
        'original_score_max_abs_difference': max(original_errors),
        'original_scores_within_tolerance': max(original_errors) <= baseline_tolerance,
        'original_score_tolerance': baseline_tolerance,
        'adapted_pickscore_difference_current_minus_source': mean_ci(deltas),
        'per_prompt_differences': deltas,
        'interpretation': 'Paired difference between trained adapters on the same prompts/noises. '
                          'Check original-score agreement before interpreting the method comparison. '
                          'These reused development prompts and one training seed do not constitute a final test.',
    }


def validate_inputs(source, adapter):
    import torch
    source, adapter = Path(source).resolve(), Path(adapter).resolve()
    config_path = source / 'train-config.json'
    if not config_path.exists():
        config_path = source / 'resolved-config.json'
    cfg = Config.load(config_path)
    for key in ('student_revision', 'pickscore_revision', 'processor_revision'):
        if not re.fullmatch(r'[0-9a-f]{40}', getattr(cfg, key)):
            raise ValueError(f'{key} is not a pinned model revision')
    if cfg.independent_model and not re.fullmatch(r'[0-9a-f]{40}', cfg.independent_revision):
        raise ValueError('Independent evaluator revision is not pinned')
    if cfg.teacher_source != 'cached_comparisons':
        raise ValueError('Matched evaluation requires cached comparison inputs')
    weights = adapter / 'pytorch_lora_weights.safetensors'
    if not weights.is_file():
        raise ValueError('Adapter must contain pytorch_lora_weights.safetensors')
    adapter_config = json.loads((adapter / 'config.json').read_text())
    for key in ('student_model', 'student_revision', 'lora_rank', 'comparison_manifest_sha256'):
        if adapter_config.get(key) != getattr(cfg, key):
            raise ValueError(f'Adapter base model, LoRA configuration, or training split differs: {key}')
    manifest = source / 'data/comparisons.jsonl'
    if digest(manifest) != cfg.comparison_manifest_sha256:
        raise ValueError('Source comparison manifest has changed')
    comparisons = read_rows(manifest)
    if any(row['prompt_id'] != i for i, row in enumerate(comparisons)):
        raise ValueError('Source comparison ordering changed')
    if any(row['split'] not in ('train', 'heldout') for row in comparisons):
        raise ValueError('Unknown comparison split')
    prompts = read_prompts(source / 'train-prompts.jsonl')
    if [r['prompt'] for r in comparisons if r['split'] == 'train'] != prompts:
        raise ValueError('Source training prompt ordering changed')
    if len({r['prompt_key'] for r in comparisons}) != len(comparisons):
        raise ValueError('Train and held-out prompts are not disjoint')
    geometry = torch.load(source / 'geometry.pt', map_location='cpu', weights_only=True)
    if geometry['protocol_hash'] != fingerprint(protocol(cfg, prompts)):
        raise ValueError('Source geometry protocol differs')
    bank = torch.load(source / 'comparison-features.pt', map_location='cpu', weights_only=True)
    mask = torch.tensor([r['split'] == 'train' for r in comparisons])
    if not torch.equal(mask, bank['train_mask']):
        raise ValueError('Feature-bank split differs')
    if len(bank['features']) != len(comparisons):
        raise ValueError('Feature-bank length differs')
    if not torch.equal(bank['features'][mask], geometry['teacher_features']):
        raise ValueError('Feature bank and geometry do not match')
    state_path = adapter / 'training-state.pt'
    if state_path.exists():
        state = torch.load(state_path, map_location='cpu', weights_only=True)
        if state.get('adapter_sha256') and state['adapter_sha256'] != digest(weights):
            raise ValueError('Exported adapter hash differs from training checkpoint')
        for name, expected in state.get('artifact_hashes', {}).items():
            if Path(name).is_absolute() or '..' in Path(name).parts or digest(source / name) != expected:
                raise ValueError(f'Checkpoint artifact hash differs: {name}')
        if state['geometry_hash'] != digest(source / 'geometry.pt'):
            raise ValueError('Checkpoint geometry hash differs from evaluation source')
    provenance_path = adapter / 'provenance.json'
    if provenance_path.exists():
        provenance = json.loads(provenance_path.read_text())
        checks = {'geometry_sha256': source / 'geometry.pt',
                  'comparison_manifest_sha256': manifest,
                  'comparison_features_sha256': source / 'comparison-features.pt',
                  'adapter_sha256': weights}
        if any(provenance.get(name) != digest(path) for name, path in checks.items()):
            raise ValueError('Adapter provenance hashes differ from evaluation inputs')
    request = json.loads((source / 'request.json').read_text())
    samples = request['eval_samples']
    if type(samples) is not int or samples < 2:
        raise ValueError('Source evaluation sample count must be at least two')
    files = ([state_path] if state_path.exists() else []) + [config_path, manifest, source / 'geometry.pt', source / 'comparison-features.pt',
             source / 'request.json', source / 'train-prompts.jsonl', weights, adapter / 'config.json']
    if provenance_path.exists():
        files.append(provenance_path)
    contract = {
        'source': str(source), 'adapter': str(adapter),
        'source_sha256': {str(p): digest(p) for p in files},
        'heldout_prompts': int((~mask).sum()), 'samples_per_prompt': samples,
        'generation': {k: getattr(cfg, k) for k in ('student_model', 'student_revision',
                       'student_resolution', 'student_steps', 'student_guidance', 'precision', 'seed')},
        'sampler': 'DDIM-eta0', 'noise_seed_namespace': 'heldout-evaluation',
        'scorer': {k: getattr(cfg, k) for k in ('pickscore_model', 'pickscore_revision',
                    'pickscore_processor', 'processor_revision')},
        'preprocess': protocol(cfg, prompts)['preprocess'],
        'evaluation_implementation': 'distillation.experiment.evaluate',
    }
    return cfg, samples, contract


def run(args):
    source, adapter, output = (Path(p).resolve() for p in (args.source, args.adapter, args.output))
    if output.exists():
        raise FileExistsError('Use a new evaluation output directory')
    if any(output.is_relative_to(p) or p.is_relative_to(output) for p in (source, adapter)):
        raise ValueError('Evaluation output must not overlap source or adapter directories')
    for name in ('HF_HUB_OFFLINE', 'HF_DATASETS_OFFLINE', 'TRANSFORMERS_OFFLINE'):
        os.environ[name] = '1'
    cfg, samples, contract = validate_inputs(source, adapter)
    from .models import require_cuda
    require_cuda(cfg)
    from .experiment import evaluate
    output.mkdir(parents=True)
    cfg.output = str(output)
    write_json(output / 'evaluation-contract.json', contract)
    write_json(output / 'resolved-config.json', cfg.to_dict())
    started = time.monotonic()
    write_json(output / 'status.json', {'status': 'running'})
    try:
        evaluate(cfg, samples, inputs=source, checkpoint=adapter)
        comparison_file = source / 'evaluation.jsonl'
        if comparison_file.exists():
            result = compare_records(read_rows(output / 'evaluation.jsonl'), read_rows(comparison_file))
            result['source_evaluation_sha256'] = digest(comparison_file)
            write_json(output / 'matched-comparison.json', result)
        for name, checksum in contract['source_sha256'].items():
            if digest(name) != checksum:
                raise ValueError('An input changed during evaluation')
        write_json(output / 'status.json', {'status': 'complete', 'seconds': time.monotonic()-started})
    except BaseException as exc:
        write_json(output / 'status.json', {'status': 'failed', 'error': str(exc)})
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--adapter', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    run(parser.parse_args())


if __name__ == '__main__':
    main()
