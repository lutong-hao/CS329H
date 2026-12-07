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
from .integrity import verify_geometry_receipt, verify_receipt
from .teacher_bank import counts as teacher_counts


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


def validate_inputs(source, adapter, *, match_source_lora_schedule=False):
    import torch
    source, adapter = Path(source).resolve(), Path(adapter).resolve()
    config_path = source / 'train-config.json'
    if not config_path.exists():
        config_path = source / 'resolved-config.json'
    cfg = Config.load(config_path)
    geometry_receipt = verify_geometry_receipt(source, cfg)
    checkpoint_receipt = verify_receipt(adapter, 'checkpoint-integrity.json',
                                        required=('pytorch_lora_weights.safetensors', 'config.json', 'training-state.pt'))
    if checkpoint_receipt:
        receipt = json.loads((adapter / 'checkpoint-integrity.json').read_text())
        if receipt['geometry_sha256'] != digest(source / 'geometry.pt'):
            raise ValueError('Checkpoint was trained with different geometry bytes')
    for key in ('student_revision', 'pickscore_revision', 'processor_revision'):
        if not re.fullmatch(r'[0-9a-f]{40}', getattr(cfg, key)):
            raise ValueError(f'{key} is not a pinned model revision')
    if cfg.teacher_source != 'cached_comparisons':
        raise ValueError('Matched evaluation requires cached comparison inputs')
    weights = adapter / 'pytorch_lora_weights.safetensors'
    if not weights.is_file():
        raise ValueError('Adapter must contain pytorch_lora_weights.safetensors')
    adapter_config = json.loads((adapter / 'config.json').read_text())
    dpo_receipt = adapter / 'dpo-checkpoint.json'
    dpo_files = []
    if dpo_receipt.exists():
        # DPO has its own training fingerprint in addition to the common
        # checkpoint byte receipt. Historical DPO exports only had this one.
        record_path = adapter.parent / 'dpo-config.json'
        record = json.loads(record_path.read_text())
        saved = json.loads(dpo_receipt.read_text())
        schema = record.get('schema_version', 1)
        step, updates = saved.get('step'), record['config']['updates']
        if type(schema) is not int or schema not in (1, 2, 3):
            raise ValueError('Unsupported DPO checkpoint schema')
        if (type(step) is not int or type(updates) is not int
                or not 1 <= step <= updates):
            raise ValueError('DPO checkpoint step is outside its prepared training budget')
        if schema == 1:
            if step != updates:
                raise ValueError('Historical DPO checkpoint must be the final update')
        else:
            if adapter.name != f'checkpoint-{step:06d}':
                raise ValueError('DPO checkpoint directory and saved step differ')
            if not checkpoint_receipt or 'training_state_sha256' not in saved:
                raise ValueError('DPO checkpoint requires verified optimizer/RNG state')
            common = json.loads((adapter / 'checkpoint-integrity.json').read_text())
            if 'step' in common and (type(common['step']) is not int or common['step'] != step):
                raise ValueError('DPO checkpoint integrity receipt and saved step differ')
        if (saved.get('training_fingerprint') != fingerprint(record)
                or saved.get('adapter_sha256') != digest(weights)
                or adapter_config != record['config']):
            raise ValueError('DPO checkpoint differs from its prepared training record')
        if record['source_files']['geometry.pt'] != digest(source / 'geometry.pt'):
            raise ValueError('DPO checkpoint evaluation geometry differs from its source')
        if 'training_state_sha256' in saved:
            state = adapter / 'training-state.pt'
            if saved['training_state_sha256'] != digest(state):
                raise ValueError('DPO checkpoint training state changed')
            dpo_files.append(state)
        dpo_files.extend((dpo_receipt, record_path))
    adapter_policy = adapter_config.get('strict_numerics', False)
    if type(adapter_policy) is not bool or adapter_policy != cfg.strict_numerics:
        raise ValueError('Adapter and evaluation source have different strict_numerics policies')
    for key in ('student_model', 'student_revision', 'lora_rank', 'comparison_manifest_sha256'):
        if adapter_config.get(key) != getattr(cfg, key):
            raise ValueError(f'Adapter base model, LoRA configuration, or training split differs: {key}')
    # The input bank sets the base sampler. Each checkpoint supplies its own adapter policy.
    if match_source_lora_schedule:
        if not dpo_receipt.is_file() or not checkpoint_receipt or not geometry_receipt:
            raise ValueError('Source-schedule comparison requires verified DPO weights and frozen source geometry')
        if cfg.lora_active_steps is None or cfg.gradient_steps != cfg.lora_active_steps:
            raise ValueError('The frozen source must specify a gated LoRA schedule')
        if adapter_config.get('student_steps') != cfg.student_steps:
            raise ValueError('Source and DPO inference schedules have different denoising step counts')
    else:
        cfg.lora_active_steps = adapter_config.get('lora_active_steps')
    if cfg.lora_active_steps is not None:
        saved_cfg = Config(**adapter_config)
        if saved_cfg.student_steps != cfg.student_steps:
            raise ValueError('Gated adapter and evaluation source have different denoising schedules')
        if not match_source_lora_schedule:
            cfg.gradient_steps = saved_cfg.gradient_steps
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
    variable = getattr(cfg, 'variable_teacher_samples', False)
    counts = teacher_counts(bank, required=variable)
    train_counts = teacher_counts(geometry, feature_key='teacher_features', required=variable)
    if not torch.equal(counts[mask], train_counts):
        raise ValueError('Teacher counts differ between feature bank and geometry')
    if variable:
        if [len(row['images']) for row in comparisons] != counts.tolist():
            raise ValueError('Teacher counts differ from the comparison manifest')
        if bank['features'].shape[1] != cfg.teacher_samples:
            raise ValueError('Teacher capacity differs from the source configuration')
    request = json.loads((source / 'request.json').read_text())
    samples = request['eval_samples']
    if type(samples) is not int or samples < 2:
        raise ValueError('Source evaluation sample count must be at least two')
    files = [config_path, manifest, source / 'geometry.pt', source / 'comparison-features.pt',
             source / 'request.json', source / 'train-prompts.jsonl', weights, adapter / 'config.json']
    files.extend(dpo_files)
    for receipt in (source / 'geometry-integrity.json', adapter / 'checkpoint-integrity.json'):
        if receipt.exists():
            files.append(receipt)
    contract = {
        'source': str(source), 'adapter': str(adapter),
        'source_sha256': {str(p): digest(p) for p in files},
        'heldout_prompts': int((~mask).sum()), 'samples_per_prompt': samples,
        'generation': {k: getattr(cfg, k) for k in ('student_model', 'student_revision', 'student_variant',
                       'student_resolution', 'student_steps', 'student_guidance', 'precision', 'strict_numerics', 'seed')},
        'numerical_policy_version': protocol(cfg, prompts).get('numerical_policy_version'),
        'sampler': 'DDIM-eta0', 'noise_seed_namespace': 'heldout-evaluation',
        'noise_generation': 'CPU float32 normal, then cast to configured precision',
        'vae_precision': 'float32', 'transport_epsilon': cfg.epsilon,
        'scorer': {k: getattr(cfg, k) for k in ('pickscore_model', 'pickscore_revision',
                    'pickscore_processor', 'processor_revision')},
        'preprocess': protocol(cfg, prompts)['preprocess'],
        'evaluation_implementation': 'distillation.experiment.evaluate',
        'geometry_integrity_receipt_verified': geometry_receipt,
        'checkpoint_integrity_receipt_verified': checkpoint_receipt,
        'teacher_sample_counts': counts.tolist(),
        'evaluation_ot': 'Fixed generated evaluation sample count versus every valid SDXL target; padding excluded',
        'dpo_training_receipt_verified': dpo_receipt.exists(),
        'integrity_note': 'Historical runs without receipts still undergo protocol/split/tensor consistency checks and input hashes are recorded; missing receipts are not claimed as verified.',
    }
    if cfg.lora_active_steps is not None:
        contract['adapter_active_step_indices'] = list(range(cfg.student_steps - cfg.lora_active_steps, cfg.student_steps))
    if match_source_lora_schedule:
        contract['adapter_schedule_policy'] = 'frozen_source'
    return cfg, samples, contract


def run(args):
    source, adapter, output = (Path(p).resolve() for p in (args.source, args.adapter, args.output))
    if output.exists():
        raise FileExistsError('Use a new evaluation output directory')
    if any(output.is_relative_to(p) or p.is_relative_to(output) for p in (source, adapter)):
        raise ValueError('Evaluation output must not overlap source or adapter directories')
    for name in ('HF_HUB_OFFLINE', 'HF_DATASETS_OFFLINE', 'TRANSFORMERS_OFFLINE'):
        os.environ[name] = '1'
    cfg, samples, contract = validate_inputs(
        source, adapter, match_source_lora_schedule=getattr(args, 'match_source_lora_schedule', False))
    from .numerics import run_with_numerics
    result = run_with_numerics(cfg, 'matched-evaluate', _run_evaluation,
                              cfg, samples, contract, source, adapter, output, output=output)
    if getattr(args, 'compare_source', None) is not None:
        # Comparing is separate postprocessing: failure does not erase the
        # completed GPU evaluation, which can be compared again later.
        from .compare_evaluations import compare_evaluations
        comparison = compare_evaluations(output, args.compare_source)
        write_json(output / 'matched-comparison.json', comparison)
    return result


def _run_evaluation(cfg, samples, contract, source, adapter, output):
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
        evaluate(cfg, samples, inputs=source, checkpoint=adapter,
                 match_source_lora_schedule=contract.get('adapter_schedule_policy') == 'frozen_source')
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
    parser.add_argument('--match-source-lora-schedule', action='store_true',
                        help='Evaluate verified DPO weights on the frozen source adapter schedule')
    parser.add_argument('--compare-source', type=Path,
                        help='Optional completed OT/DPO evaluation to compare after evaluation')
    run(parser.parse_args())


if __name__ == '__main__':
    main()
