"""Bounded fixed-training-prompt overfit diagnostic, always starting with fresh LoRA.

Evaluations reuse the optimized prompts/noise and are diagnostics, not evidence of
held-out quality. Existing source files and adapters are never modified or loaded
as initialization. Model libraries are imported only after argument parsing.
"""
from __future__ import annotations

import argparse
from dataclasses import replace
import hashlib
import json
import math
import os
from pathlib import Path
import random
import re
import time

from .config import Config, fingerprint, protocol, read_prompts


MODES = ('selective', 'euclidean', 'reward')


def digest(path):
    result = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            result.update(chunk)
    return result.hexdigest()


def adapter_sha256(adapter):
    """Hash adapter tensor contents independently of config or mapping order."""
    import torch
    result = hashlib.sha256(b'controlled-lora-tensors-v1\0')
    if not adapter or any(not isinstance(name, str) for name in adapter):
        raise ValueError('Expected a nonempty adapter mapping with string tensor names')
    for name in sorted(adapter):
        value = adapter[name]
        if not isinstance(value, torch.Tensor):
            raise TypeError(f'Adapter value is not a tensor: {name}')
        value = value.detach().cpu().contiguous()
        header = json.dumps(dict(name=name, shape=list(value.shape), dtype=str(value.dtype)),
                            sort_keys=True, separators=(',', ':')).encode()
        # View bytes so bfloat16 and other tensor dtypes do not require NumPy
        # dtype support. Reshape also permits scalar tensors.
        raw = value.reshape(-1).view(torch.uint8).numpy().tobytes()
        result.update(len(header).to_bytes(8, 'little'))
        result.update(header)
        result.update(len(raw).to_bytes(8, 'little'))
        result.update(raw)
    return result.hexdigest()


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')


def append_json(path, value):
    with Path(path).open('a') as stream:
        stream.write(json.dumps(value, allow_nan=False) + '\n')


def fixed_plan(total_prompts, count, seed, student_samples=2, teacher_samples=2,
               teacher_counts=None):
    if type(count) is not int or not 1 <= count <= min(8, total_prompts):
        raise ValueError('Use between 1 and 8 existing training prompts')
    if student_samples not in (2, 4, 8, 16) or type(teacher_samples) is not int or teacher_samples < 2:
        raise ValueError('Use 2, 4, 8 or 16 student samples and at least two teacher samples')
    if teacher_counts is not None and (len(teacher_counts) != total_prompts
            or any(type(n) is not int or n < 2 for n in teacher_counts)):
        raise ValueError('Teacher counts must give one valid integer count per prompt')
    ids = random.Random(seed).sample(range(total_prompts), count)
    rows = []
    for prompt_id in ids:
        seeds = [int.from_bytes(hashlib.sha256(
            f'{seed}:controlled-fixed-v1:{prompt_id}:{j}'.encode()).digest()[:8], 'little') % (2**63 - 1)
                 for j in range(student_samples)]
        actual = teacher_samples if teacher_counts is None else min(teacher_samples, teacher_counts[prompt_id])
        rows.append(dict(prompt_id=prompt_id, student_seeds=seeds, teacher_indices=list(range(actual))))
    return rows


def scheduled_prompt(plan, successful_updates):
    if not plan or successful_updates < 0:
        raise ValueError('A nonempty fixed plan and nonnegative update count are required')
    return plan[successful_updates % len(plan)]


def objective_name(mode):
    return {'selective': 'selective_transport', 'euclidean': 'euclidean_transport',
            'reward': 'negative_pickscore'}[mode]


def objective_value(losses, mode, preservation_weight):
    if mode not in MODES or not math.isfinite(preservation_weight) or preservation_weight < 0:
        raise ValueError('Invalid diagnostic objective')
    return losses[objective_name(mode)] + preservation_weight * losses['preservation']


def replay_backward(current, seeds, sample_feature, loss_function, scaler, check_replay):
    """Differentiate the coupled feature loss once, then replay each sample.

    This is shared by the real diagnostic and CPU chain-rule/guard tests.
    ``sample_feature`` returns one differentiable feature row for a fixed seed.
    """
    import torch
    from .probe import require_finite
    if current.shape[0] != len(seeds):
        raise ValueError('One first-pass feature row is required per fixed seed')
    leaf = current.detach().requires_grad_(True)
    loss = loss_function(leaf)
    if loss.ndim != 0:
        raise ValueError('The complete multi-image objective must be scalar')
    require_finite(loss, 'controlled objective')
    cotangent, = torch.autograd.grad(loss, leaf)
    require_finite(cotangent, 'controlled feature gradient')
    comparisons = []
    for j, seed in enumerate(seeds):
        replayed = sample_feature(seed)
        comparisons.append(check_replay(current[j:j + 1], replayed, j))
        vjp = (replayed * cotangent[j:j + 1].detach()).sum()
        require_finite(vjp, 'controlled replay VJP')
        scaler.scale(vjp).backward()
        del replayed, vjp
    return comparisons


def frozen_update_features(student, encoder, conditioning, seeds, gradient_steps, prefixes):
    """Forward-only metrics on captured, detached truncated-prefix inputs.

    ``StudentSampler.sample`` enables the suffix graph when gradient_steps is
    positive, even inside no_grad. Discard it after each encoded image here;
    this helper neither differentiates nor changes parameter gradients.
    """
    import torch
    if not seeds or set(prefixes) != set(seeds):
        raise ValueError('A fixed prefix is required for each selected noise seed')
    values = []
    with torch.no_grad():
        for seed in seeds:
            if prefixes[seed].requires_grad:
                raise ValueError('Frozen update prefixes must be detached')
            image = student.sample(student.noise(seed), conditioning, gradient_steps,
                                   prefix=prefixes[seed])
            values.append(encoder.encode_images(image).detach())
            del image
    return torch.cat(values)


def validated_update_scales(scales):
    values = list(scales)
    if (not values or any(not math.isfinite(value) or not 0 < value <= 1 for value in values)
            or len(set(values)) != len(values)):
        raise ValueError('--update-scales must contain distinct, positive finite values at most 1')
    return values


def actual_update_scale_checks(parameters, before_parameters, metric_function,
                               before_metrics, after_metrics, first_order_changes, scales):
    """Inspect the recorded Adam displacement without taking any optimizer steps.

    ``metric_function`` must use the same detached pre-update prefixes as the
    cached metrics. Predictions are keyed by metric name and equal g dot delta
    for the *actual* unscaled update. Parameter writes round to storage dtype;
    report that rounding separately from the finite-step linearization error.
    """
    import torch
    scales = validated_update_scales(scales)
    if not parameters or len(parameters) != len(before_parameters):
        raise ValueError('One pre-update tensor is required per parameter')
    before = [value.detach().cpu().double().clone() for value in before_parameters]
    post = [value.detach().clone() for value in parameters]
    if any(old.shape != new.shape or not torch.isfinite(old).all() or not torch.isfinite(new).all()
           for old, new in zip(before, post)):
        raise ValueError('Pre/post update parameters must have matching shapes and finite values')
    if (set(before_metrics) != set(after_metrics) or not set(first_order_changes) <= set(before_metrics)
            or any(not math.isfinite(value) for mapping in (before_metrics, after_metrics, first_order_changes)
                   for value in mapping.values())):
        raise ValueError('Expected matching finite metrics and finite first-order predictions')
    delta = [new.cpu().double() - old for old, new in zip(before, post)]
    cpu_rng = torch.random.get_rng_state().clone()
    cuda_rng = torch.cuda.get_rng_state_all() if torch.cuda.is_initialized() else None
    python_rng = random.getstate()

    def restore_rng():
        torch.random.set_rng_state(cpu_rng)
        if cuda_rng is not None:
            torch.cuda.set_rng_state_all(cuda_rng)
        random.setstate(python_rng)

    def norm(values):
        return math.sqrt(sum(float(value.square().sum()) for value in values))

    def maximum(values):
        return max((float(value.abs().max()) for value in values if value.numel()), default=0.)

    records = []
    try:
        for scale in scales:
            intended = [scale * value for value in delta]
            with torch.no_grad():
                for parameter, old, step, saved in zip(parameters, before, intended, post):
                    parameter.copy_(saved if scale == 1 else (old + step).to(parameter))
            stored = [parameter.detach().cpu().double() - old for parameter, old in zip(parameters, before)]
            rounding = [actual - target for actual, target in zip(stored, intended)]
            intended_norm, stored_norm, rounding_norm = norm(intended), norm(stored), norm(rounding)
            restore_rng()
            if scale == 1:
                measured = dict(after_metrics)
            else:
                with torch.no_grad():
                    measured = metric_function()
            if set(measured) != set(before_metrics) or any(not math.isfinite(value) for value in measured.values()):
                raise ValueError('Scale-check metrics must retain the finite baseline metric keys')
            changes = {name: measured[name] - value for name, value in before_metrics.items()}
            predictions = {name: scale * value for name, value in first_order_changes.items()}
            records.append(dict(scale=scale, metrics=measured, changes=changes,
                first_order_loss_changes=predictions,
                linearization_residuals={name: changes[name] - value for name, value in predictions.items()},
                parameter_displacement=dict(intended_l2=intended_norm, stored_l2=stored_norm,
                    intended_max_abs=maximum(intended), stored_max_abs=maximum(stored),
                    rounding_l2=rounding_norm, rounding_max_abs=maximum(rounding),
                    rounding_relative_l2=rounding_norm / intended_norm if intended_norm else 0.,
                    stored_to_intended_norm_ratio=stored_norm / intended_norm if intended_norm else None,
                    changed_elements=sum(int(torch.count_nonzero(value)) for value in stored),
                    total_elements=sum(value.numel() for value in stored)),
                reused_post_update_metrics=scale == 1))
    finally:
        with torch.no_grad():
            for parameter, saved in zip(parameters, post):
                parameter.copy_(saved)
        restore_rng()
    return dict(records=records,
        parameterization='Pre-update parameters + scale * actual stored post-AdamW displacement; rounded to parameter storage dtype.',
        rng_policy='Identical torch CPU/CUDA and Python RNG state for scale forwards; entry RNG and exact post-update parameters restored afterward.',
        interpretation='Predictions are scale times the pre-update truncated gradient dot the actual AdamW displacement. Residuals include finite-step curvature, numerical error and storage rounding. This is a diagnostic, not a line search; it does not change the optimizer, learning rate or accepted update.')


def validate_args(args):
    for name, upper in (('updates', 200), ('prompts', 8), ('evaluate_every', 200), ('gradient_every', 200)):
        value = getattr(args, name)
        if type(value) is not int or not 1 <= value <= upper:
            raise ValueError(f'--{name.replace("_", "-")} must be between 1 and {upper}')
    if args.mode not in MODES:
        raise ValueError('Unknown diagnostic mode')
    if not math.isfinite(args.preservation_weight) or args.preservation_weight < 0:
        raise ValueError('--preservation-weight must be finite and nonnegative')
    for name in ('learning_rate', 'max_grad_norm'):
        value = getattr(args, name)
        if value is not None and (not math.isfinite(value) or value <= 0):
            raise ValueError(f'--{name.replace("_", "-")} must be positive and finite')
    if getattr(args, 'update_scales', None) is not None:
        validated_update_scales(args.update_scales)
        if not getattr(args, 'check_frozen_update', False):
            raise ValueError('--update-scales requires --check-frozen-update')
    source, output = args.source.resolve(), args.output.resolve()
    if output == source or output.is_relative_to(source):
        raise ValueError('Diagnostic output must be outside the immutable source run')
    if output.exists():
        raise FileExistsError('Diagnostic output already exists; choose a new directory')


def source_inputs(source, *, return_integrity=False):
    """Validate train-only ordering and protocol without importing GPU libraries."""
    from .integrity import verify_geometry_receipt
    source = Path(source).resolve()
    config_name = 'train-config.json' if (source / 'train-config.json').is_file() else 'resolved-config.json'
    required = (config_name, 'train-prompts.jsonl', 'protocol.json', 'geometry.pt', 'data/comparisons.jsonl')
    for name in required:
        path = source / name
        if not path.is_file() or not path.resolve().is_relative_to(source):
            raise ValueError(f'Missing or external source input: {name}')
    cfg = Config.load(source / config_name)
    receipt_verified = verify_geometry_receipt(source, cfg)
    integrity = dict(geometry_receipt_verified=receipt_verified, legacy_unverified=not receipt_verified,
        interpretation=('Frozen geometry, comparison features, and manifest match the recorded preparation hashes.'
                        if receipt_verified else 'Legacy run has no geometry-integrity receipt; current bytes and manifest protocol are checked, but original preparation-time hashes cannot be verified.'))
    if cfg.teacher_source != 'cached_comparisons':
        raise ValueError('Expected cached comparison geometry')
    for name in ('student_revision', 'pickscore_revision', 'processor_revision'):
        if not re.fullmatch(r'[0-9a-f]{40}', getattr(cfg, name)):
            raise ValueError(f'{name} must be a pinned commit')
    prompts = read_prompts(source / 'train-prompts.jsonl')
    rows = [json.loads(line) for line in (source / 'data/comparisons.jsonl').read_text().splitlines() if line.strip()]
    if any(row.get('split') not in ('train', 'heldout') for row in rows):
        raise ValueError('Unexpected source split')
    training = [row for row in rows if row['split'] == 'train']
    if [row['prompt'] for row in training] != prompts:
        raise ValueError('Training prompt order differs from cached comparisons')
    normalized = lambda value: ' '.join(value.casefold().split())
    if set(map(normalized, prompts)) & {normalized(row['prompt']) for row in rows if row['split'] == 'heldout'}:
        raise ValueError('Source training and held-out prompts overlap')
    minimum = cfg.min_teacher_samples if cfg.variable_teacher_samples else cfg.teacher_samples
    if any(row.get('prompt_id') != i or not minimum <= len(row.get('images', [])) <= cfg.teacher_samples
           for i, row in enumerate(training)):
        raise ValueError('Source training IDs/teacher pairs do not match geometry ordering')
    expected = protocol(cfg, prompts)
    if json.loads((source / 'protocol.json').read_text()) != expected:
        raise ValueError('Source protocol differs from its saved configuration')
    hashes = {name: digest(source / name) for name in required}
    if receipt_verified:
        hashes.update({name: digest(source / name) for name in ('geometry-integrity.json', 'comparison-features.pt')})
    if hashes['data/comparisons.jsonl'] != cfg.comparison_manifest_sha256:
        raise ValueError('Comparison manifest does not match the pinned source hash')
    result = cfg, prompts, hashes
    return (*result, integrity) if return_integrity else result


def run(args):
    # Import here so --help remains usable before installing GPU dependencies.
    # The context must precede _run and every CUDA query/model construction.
    from .numerics import strict_numerics, source_strict_numerics
    enabled = getattr(args, 'strict_numerics', False) or source_strict_numerics(getattr(args, 'source', None))
    with strict_numerics(enabled=enabled) as policy:
        return _run(args, policy)


def _run(args, numerical_policy):
    validate_args(args)
    source, output = args.source.resolve(), args.output.resolve()
    cfg, prompts, hashes, source_integrity = source_inputs(source, return_integrity=True)
    source_cfg = cfg
    student_samples = getattr(args, 'student_samples', 2)
    teacher_samples = getattr(args, 'teacher_samples', None) or cfg.teacher_samples
    if teacher_samples > cfg.teacher_samples:
        raise ValueError('Requested teacher samples exceed the source bank; rebuild the bank with more teacher images first')
    manifest_rows = [json.loads(line) for line in (source / 'data/comparisons.jsonl').read_text().splitlines() if line.strip()]
    source_teacher_counts = [len(row['images']) for row in manifest_rows if row['split'] == 'train']
    plan = fixed_plan(len(prompts), args.prompts, cfg.seed, student_samples, teacher_samples,
                      teacher_counts=source_teacher_counts)
    if args.gradient_steps is not None and not 1 <= args.gradient_steps <= cfg.student_steps:
        raise ValueError('--gradient-steps must be within the source sampling schedule')
    cfg = replace(cfg, output=str(output), updates=args.updates,
                  learning_rate=args.learning_rate or cfg.learning_rate,
                  max_grad_norm=args.max_grad_norm or cfg.max_grad_norm,
                  gradient_steps=args.gradient_steps or cfg.gradient_steps,
                  preservation_weight=args.preservation_weight, student_batch=student_samples, teacher_batch=teacher_samples,
                  accumulation_steps=1,  # This diagnostic takes one fixed prompt per update.
                  precision=getattr(args, 'precision', None) or cfg.precision,
                  activation_checkpointing=(cfg.activation_checkpointing if getattr(args, 'checkpointing', None) is None else args.checkpointing == 'on'))
    output.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    report = dict(status='starting', diagnostic_only=True, mode=args.mode,
                  source=str(source), source_hashes=hashes, source_integrity=source_integrity, configuration=cfg.to_dict(),
                  numerics_policy=numerical_policy,
                  diagnostic_options=dict(evaluate_every=args.evaluate_every, gradient_every=args.gradient_every,
                      check_frozen_update=getattr(args, 'check_frozen_update', False),
                      trace_gradients=getattr(args, 'trace_gradients', False),
                      strict_numerics=getattr(args, 'strict_numerics', False)),
                  plan=plan, initialization='Fresh standard zero-effect LoRA; no source adapter loaded',
                  schedule='One fixed prompt per successful update, deterministic round robin; fixed noises and teacher selection saved in plan',
                  optimizer_updates=0, evaluations=[], gradient_probes=[],
                  limitations=['These same training prompts and noises are optimized and evaluated; this is not held-out quality evidence.',
                               'VJPs differentiate only the configured final gradient_steps, not necessarily the entire denoising trajectory.',
                               'Ordinary before/after metrics regenerate the complete denoising path; gradient dot parameter displacement predicts the fixed-prefix truncated objective only. Optional frozen-prefix update metrics isolate this distinction.',
                               'Modes change the objective and its scale. Reward mode is a positive control, not a controlled proof of comparative quality.',
                               'Component gradients are measured before clipping; a large norm or clipping fraction alone does not identify a failure cause.'])
    if getattr(args, 'update_scales', None) is not None:
        report['diagnostic_options']['update_scales'] = args.update_scales
    write_json(output / 'report.json', report)
    write_json(output / 'diagnostic-config.json', cfg.to_dict())
    try:
        for key in ('HF_HUB_OFFLINE', 'HF_DATASETS_OFFLINE', 'TRANSFORMERS_OFFLINE'):
            os.environ[key] = '1'
        import torch
        from .numerics import numerics_settings
        from .models import PickScoreFeatures, StudentSampler, require_cuda
        from .precision import scaled_optimizer_update
        from .probe import (compare_features, component_feature_gradients, gradient_statistics,
                            gradient_alignment, module_gradient_statistics, parameter_update_statistics,
                            GradientTrace, replay_parameter_gradients, require_finite)
        from peft import get_peft_model_state_dict, set_peft_model_state_dict
        from .diagnostic_metrics import diversity, metric_reward_calibration
        from .transport import Transport, preservation
        require_cuda(cfg)
        bank = torch.load(source / 'geometry.pt', map_location='cpu', weights_only=True)
        if bank['protocol_hash'] != fingerprint(protocol(source_cfg, prompts)):
            raise ValueError('Source geometry protocol hash differs from the saved inputs')
        if bank['teacher_features'].shape[:2] != (len(prompts), source_cfg.teacher_samples):
            raise ValueError('Source teacher bank does not match training prompt/pair counts')
        from .teacher_bank import counts as teacher_bank_counts
        actual_counts = teacher_bank_counts(bank, feature_key='teacher_features',
                                           required=source_cfg.variable_teacher_samples)
        if actual_counts.tolist() != source_teacher_counts:
            raise ValueError('Source teacher bank counts differ from the comparison manifest')
        for name in ('U', 'root', 'teacher_features'):
            require_finite(bank[name], f'source {name}')
        torch.manual_seed(cfg.seed)
        torch.cuda.manual_seed_all(cfg.seed)
        rng = torch.Generator(device='cpu').manual_seed(cfg.seed)
        student, features = StudentSampler(cfg, trainable=True), PickScoreFeatures(cfg)
        parameters = student.parameters()
        if not parameters or any(parameter.dtype != torch.float32 for parameter in parameters):
            raise ValueError('Expected float32 LoRA master parameters')
        initial_state_path = getattr(args, 'initial_state', None)
        if initial_state_path is not None:
            initial_state_path = initial_state_path.resolve()
            initial = torch.load(initial_state_path, map_location='cpu', weights_only=True)
            if initial.get('step') != 0 or initial.get('source_hashes') != hashes or initial.get('fixed_plan') != plan:
                raise ValueError('Shared initialization must be step zero with identical source hashes and fixed plan')
            adapter = initial['adapter']
            fresh = get_peft_model_state_dict(student.pipe.unet)
            if set(adapter) != set(fresh) or any(value.dtype != torch.float32 or value.shape != fresh[name].shape for name, value in adapter.items()):
                raise ValueError('Shared initialization adapter differs in keys, shapes, or dtype')
            for name, value in adapter.items():
                require_finite(value, f'initial adapter {name}')
            set_peft_model_state_dict(student.pipe.unet, adapter, adapter_name='default')
            installed = get_peft_model_state_dict(student.pipe.unet)
            if any(not torch.equal(installed[name].detach().cpu(), value) for name, value in adapter.items()):
                raise ValueError('Shared initial adapter did not restore exactly')
            torch.set_rng_state(initial['cpu_rng'])
            torch.cuda.set_rng_state_all(initial['cuda_rng'])
            rng.set_state(initial['sampling_rng'])
            report['initialization'] = 'Exact shared step-zero adapter and RNG state; fresh AdamW with no optimizer updates'
            report['shared_initial_state_sha256'] = digest(initial_state_path)
            del initial, adapter, fresh, installed
        report['initial_adapter_sha256'] = adapter_sha256(get_peft_model_state_dict(student.pipe.unet))
        parameter_names = [name for name, parameter in student.pipe.unet.named_parameters() if parameter.requires_grad]
        optimizer = torch.optim.AdamW(parameters, lr=cfg.learning_rate, weight_decay=0.0)
        scaler = torch.amp.GradScaler('cuda', enabled=cfg.precision == 'fp16', init_scale=1024.0)
        geometry = {name: bank[name].to('cuda') for name in ('U', 'root')}
        transport = Transport(cfg.epsilon)
        def save_state(name, step):
            torch.save(dict(step=step, configuration=cfg.to_dict(), source_hashes=hashes,
                adapter={key: value.detach().cpu().clone() for key, value in get_peft_model_state_dict(student.pipe.unet).items()},
                optimizer=optimizer.state_dict(), scaler=scaler.state_dict(),
                cpu_rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state_all(),
                sampling_rng=rng.get_state(), fixed_plan=plan), output / name)

        save_state('initial-state.pt', 0)
        report['initial_state_sha256'] = digest(output / 'initial-state.pt')
        cache = {}
        for item in plan:
            pid = item['prompt_id']
            conditioning = student.conditioning(prompts[pid])
            with torch.no_grad():
                text = features.encode_text([prompts[pid]])
                original = []
                for seed in item['student_seeds']:
                    with student.original():
                        original.append(features.encode_images(student.sample(student.noise(seed), conditioning)))
            cache[pid] = dict(conditioning=conditioning, text=text, original=torch.cat(original).detach(),
                              teacher=bank['teacher_features'][pid, item['teacher_indices']].to('cuda'))
        report['runtime'] = dict(torch=torch.__version__, cuda=torch.version.cuda,
                                 gpu=torch.cuda.get_device_name(0), precision=cfg.precision,
                                 parameter_dtype='float32', gradient_norm_reduction='float32 training; float64 CPU component probes',
                                 strict_numerics_requested=numerical_policy['enabled'],
                                 **numerics_settings())
        report['status'] = 'running'
        warnings = []

        def checked_replay(first, replayed, where):
            result = compare_features(first, replayed)
            if result['status'] == 'severe':
                raise FloatingPointError(f'Severe replay/initialization mismatch at {where}: {result}')
            if result['status'] == 'warning':
                warnings.append(dict(where=where, **result))
            return result

        def sample_features(item, gradient=False):
            c = cache[item['prompt_id']]['conditioning']
            return torch.cat([features.encode_images(student.sample(student.noise(seed), c,
                                 cfg.gradient_steps if gradient else 0)) for seed in item['student_seeds']])

        def all_losses(x, pid):
            c = cache[pid]
            ids = torch.tensor([pid], device='cuda')
            return dict(selective_transport=transport(x[None], c['teacher'][None], geometry, ids),
                        euclidean_transport=transport(x[None], c['teacher'][None], geometry, ids, euclidean=True),
                        preservation=preservation(x, c['original'], geometry['U']),
                        negative_pickscore=-features.score(x, c['text']).mean())

        def metrics(x, pid):
            c = cache[pid]
            losses = all_losses(x, pid)
            for name, value in losses.items():
                require_finite(value, name)
            current = -float(losses['negative_pickscore'])
            original = float(features.score(c['original'], c['text']).mean())
            return {**{name: float(value) for name, value in losses.items()},
                    'objective': float(objective_value(losses, args.mode, cfg.preservation_weight)),
                    'pickscore': current, 'original_pickscore': original, 'pickscore_gain': current - original,
                    'teacher_pickscore': float(features.score(c['teacher'], c['text']).mean()),
                    'projected_drift_squared': float(((x - c['original']) @ geometry['U']).square().sum(-1).mean())}

        def evaluate(step, gradient_probe=False):
            records, sums, full_gradients = [], {}, None
            optimizer.zero_grad(set_to_none=True)
            for item in plan:
                pid = item['prompt_id']
                with torch.no_grad():
                    current = sample_features(item)
                    row = dict(prompt_id=pid, **metrics(current, pid), diversity={
                        'student': diversity(current, U=geometry['U']),
                        'original': diversity(cache[pid]['original'], U=geometry['U']),
                        'teacher': diversity(cache[pid]['teacher'], U=geometry['U'])})
                    comparison_features = torch.cat([cache[pid]['teacher'], cache[pid]['original'], current])
                    row['local_metric_reward_check'] = metric_reward_calibration(
                        comparison_features, features.score(comparison_features, cache[pid]['text']),
                        geometry['U'], geometry['root'][pid], labels=(
                            [f'teacher-{j}' for j in range(len(cache[pid]['teacher']))] +
                            [f'original-{j}' for j in range(len(cache[pid]['original']))] +
                            [f'current-{j}' for j in range(len(current))]))
                    del comparison_features
                if step == 0:
                    row['zero_lora_vs_original'] = checked_replay(cache[pid]['original'], current, f'zero LoRA prompt {pid}')
                for name, value in row.items():
                    if name != 'prompt_id' and isinstance(value, (int, float)):
                        sums[name] = sums.get(name, 0.0) + value / len(plan)
                if gradient_probe:
                    def components(x):
                        values = all_losses(x, pid)
                        return dict(alignment=values[objective_name(args.mode)],
                                    preservation=values['preservation'], reward=values['negative_pickscore'])
                    _, cotangents = component_feature_gradients(current, components)
                    trace = GradientTrace() if getattr(args, 'trace_gradients', False) else None
                    def replay(seed):
                        c = cache[pid]['conditioning']
                        return features.encode_images(student.sample(student.noise(seed), c, cfg.gradient_steps, trace=trace), trace=trace)
                    grads, replayed, scaling = replay_parameter_gradients(
                        replay, item['student_seeds'], cotangents, parameters,
                        initial_scale=1024.0 if cfg.precision == 'fp16' else 1.0,
                        max_retries=10 if cfg.precision == 'fp16' else 0, trace=trace)
                    row['replay'] = checked_replay(current, replayed, f'probe step {step} prompt {pid}')
                    row['component_gradients'] = gradient_statistics(grads['alignment'], grads['preservation'], cfg.preservation_weight)
                    row['component_gradients']['transport_label'] = objective_name(args.mode)
                    row['vjp_scaling'] = scaling
                    row['component_alignment'] = gradient_alignment(grads)
                    row['lora_modules'] = module_gradient_statistics(parameter_names, grads)
                    if full_gradients is None:
                        full_gradients = {name: [value / len(plan) for value in values] for name, values in grads.items()}
                    else:
                        for name, values in grads.items():
                            for total, value in zip(full_gradients[name], values):
                                total.add_(value / len(plan))
                    del grads, replayed, cotangents
                records.append(row)
            entry = dict(step=step, scope='All fixed training prompts/noises; post-update parameters', mean=sums, prompts=records)
            if full_gradients is not None:
                combined = [left + cfg.preservation_weight * right for left, right in
                            zip(full_gradients['alignment'], full_gradients['preservation'])]
                alignment = gradient_statistics(combined, full_gradients['reward'], 1.0)
                stats = gradient_statistics(full_gradients['alignment'], full_gradients['preservation'], cfg.preservation_weight)
                stats['transport_label'] = objective_name(args.mode)
                report['gradient_probes'].append(dict(step=step, scope='Gradient of mean objective over all fixed prompts',
                    components=stats, pairwise_alignment=gradient_alignment({**full_gradients, 'combined': combined}),
                    negative_reward_gradient_norm=alignment['raw_preservation_norm'],
                    objective_negative_reward_cosine=alignment['transport_preservation_cosine'],
                    interpretation='Positive cosine means a sufficiently small plain-gradient descent step would locally increase reward under this truncated derivative; Adam/clipping and finite updates need not follow that direction exactly.'))
            report['evaluations'].append(entry)
            append_json(output / 'fixed-evaluation.jsonl', entry)
            write_json(output / 'report.json', report)
            print('FIXED_EVALUATION ' + json.dumps(dict(step=step, **sums)), flush=True)

        evaluate(0, gradient_probe=True)
        clipped, retries = 0, []
        for completed in range(args.updates):
            item = scheduled_prompt(plan, completed)
            pid = item['prompt_id']
            step_start = time.monotonic()
            torch.cuda.reset_peak_memory_stats()
            before_parameters = [parameter.detach().cpu().double().clone() for parameter in parameters]
            # Inspect component directions on the SAME batch at selected steps;
            # this remains independent of the actual scaled/clipped Adam update.
            update_grads = None
            frozen_prefixes, frozen_before, frozen_baseline = None, None, None
            if completed == 0 or (completed + 1) % args.gradient_every == 0 or completed + 1 == args.updates:
                with torch.no_grad():
                    first = sample_features(item)
                def update_components(x):
                    losses = all_losses(x, pid)
                    return dict(matching=losses[objective_name(args.mode)], preservation=losses['preservation'],
                                negative_reward=losses['negative_pickscore'])
                _, update_cotangents = component_feature_gradients(first, update_components)
                def update_replay(seed):
                    return features.encode_images(student.sample(student.noise(seed), cache[pid]['conditioning'], cfg.gradient_steps))
                update_grads, replayed, _ = replay_parameter_gradients(update_replay, item['student_seeds'],
                    update_cotangents, parameters, initial_scale=1024.0 if cfg.precision == 'fp16' else 1.0,
                    max_retries=10 if cfg.precision == 'fp16' else 0)
                update_grads['combined'] = [a + cfg.preservation_weight * b for a, b in
                    zip(update_grads['matching'], update_grads['preservation'])]
                checked_replay(first, replayed, f'pre-update component probe {completed + 1}')
                if getattr(args, 'check_frozen_update', False):
                    conditioning = cache[pid]['conditioning']
                    frozen_prefixes = {seed: student.freeze_prefix(student.noise(seed), conditioning, cfg.gradient_steps)
                                       for seed in item['student_seeds']}
                    frozen_features = frozen_update_features(student, features, conditioning,
                        item['student_seeds'], cfg.gradient_steps, frozen_prefixes)
                    frozen_baseline = checked_replay(first, frozen_features,
                        f'fixed-prefix pre-update baseline {completed + 1}')
                    with torch.no_grad():
                        frozen_before = metrics(frozen_features, pid)
                    del frozen_features
                del first, replayed, update_cotangents

            def backward():
                with torch.no_grad():
                    current = sample_features(item)
                    values = metrics(current, pid)
                def replay(seed):
                    c = cache[pid]['conditioning']
                    return features.encode_images(student.sample(student.noise(seed), c, cfg.gradient_steps))
                comparisons = replay_backward(current, item['student_seeds'], replay,
                    lambda x: objective_value(all_losses(x, pid), args.mode, cfg.preservation_weight), scaler,
                    lambda first, actual, j: checked_replay(first, actual, f'update {completed + 1} sample {j}'))
                return dict(metrics=values, replay=comparisons)

            def record_retry(event, result):
                record = dict(step=completed + 1, prompt_id=pid, **event)
                retries.append(record)
                append_json(output / 'amp-retries.jsonl', record)

            result, norm = scaled_optimizer_update(backward, parameters, optimizer, scaler, rng,
                                                    cfg.max_grad_norm, on_retry=record_retry)
            for parameter in parameters:
                require_finite(parameter, 'updated LoRA parameter')
            norm = float(norm)
            clipped += norm > cfg.max_grad_norm
            displacement = parameter_update_statistics(before_parameters, parameters, update_grads)
            with torch.no_grad():
                after_values = metrics(sample_features(item), pid)
            frozen_update = None
            if frozen_prefixes is not None:
                frozen_features = frozen_update_features(student, features, cache[pid]['conditioning'],
                    item['student_seeds'], cfg.gradient_steps, frozen_prefixes)
                with torch.no_grad():
                    frozen_after = metrics(frozen_features, pid)
                frozen_update = dict(before=frozen_before, after=frozen_after,
                    changes={name: frozen_after[name] - value for name, value in frozen_before.items()},
                    baseline_features=frozen_baseline,
                    gradient_component_metric_keys=dict(matching=objective_name(args.mode),
                        preservation='preservation', negative_reward='negative_pickscore', combined='objective'),
                    prefix_policy='Exact detached prefixes captured at the unperturbed pre-update adapter are reused before and after the actual clipped AdamW update. This checks the truncated objective; no optimizer or backward operation is invoked by the metric forwards.')
                del frozen_features
                if getattr(args, 'update_scales', None) is not None:
                    def scaled_update_metrics():
                        current = frozen_update_features(student, features, cache[pid]['conditioning'],
                            item['student_seeds'], cfg.gradient_steps, frozen_prefixes)
                        return metrics(current, pid)
                    predictions = {frozen_update['gradient_component_metric_keys'][name]: value
                                   for name, value in displacement['first_order_loss_changes'].items()}
                    frozen_update['scale_check'] = actual_update_scale_checks(parameters, before_parameters,
                        scaled_update_metrics, frozen_before, frozen_after, predictions, args.update_scales)
                del frozen_prefixes
            del update_grads
            torch.cuda.synchronize()
            row = dict(step=completed + 1, prompt_id=pid, student_seeds=item['student_seeds'],
                       scope='Same fixed training prompt and noises, measured before and after the actual optimizer update',
                       update_interpretation='after_update and same_batch_changes regenerate the entire sampler, including the prefix. parameter_update.first_order_loss_changes uses the truncated derivative; compare it with frozen_prefix_update.changes when present, allowing for finite-step curvature and Adam direction.',
                       **result['metrics'], grad_norm=norm, clip_threshold=cfg.max_grad_norm,
                       clipping_factor=min(1.0, cfg.max_grad_norm / (norm + 1e-6)), parameter_delta_l2=displacement['l2'],
                       parameter_update=displacement, after_update=after_values,
                       same_batch_changes={name: after_values[name] - value for name, value in result['metrics'].items()},
                       replay=result['replay'], learning_rate=cfg.learning_rate,
                       seconds=time.monotonic() - step_start, peak_cuda_gib=torch.cuda.max_memory_allocated() / 2**30)
            if frozen_update is not None:
                row['frozen_prefix_update'] = frozen_update
            append_json(output / 'train.jsonl', row)
            report['optimizer_updates'] = completed + 1
            probe_now = (completed + 1) % args.gradient_every == 0 or completed + 1 == args.updates
            if probe_now or (completed + 1) % args.evaluate_every == 0:
                evaluate(completed + 1, gradient_probe=probe_now)
        save_state('final-state.pt', args.updates)
        report['final_state_sha256'] = digest(output / 'final-state.pt')
        if args.save_final_adapter:
            from diffusers import StableDiffusionPipeline
            from diffusers.utils import convert_state_dict_to_diffusers
            from peft import get_peft_model_state_dict
            state = {name: value.detach().cpu().clone() for name, value in get_peft_model_state_dict(student.pipe.unet).items()}
            StableDiffusionPipeline.save_lora_weights(save_directory=str(output / 'adapter-final'),
                unet_lora_layers=convert_state_dict_to_diffusers(state), safe_serialization=True)
            write_json(output / 'adapter-final' / 'config.json', cfg.to_dict())
            report['saved_adapter'] = 'adapter-final'
        report.update(status='complete_with_warnings' if warnings else 'complete', warnings=warnings,
                      clipped_updates=clipped, clipping_fraction=clipped / args.updates,
                      amp_retry_events=len(retries), seconds=time.monotonic() - started,
                      source_hashes_unchanged=all(digest(source / name) == value for name, value in hashes.items()))
        if not report['source_hashes_unchanged']:
            raise RuntimeError('Source inputs changed during this diagnostic; results must not be interpreted as a fixed-input experiment')
        write_json(output / 'report.json', report)
        print('CONTROLLED_DIAGNOSTIC_COMPLETE ' + str(output / 'report.json'), flush=True)
        return report
    except Exception as error:
        report.update(status='failed', error=f'{type(error).__name__}: {error}', seconds=time.monotonic() - started)
        write_json(output / 'report.json', report)
        raise


def parser():
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument('--source', type=Path, required=True, help='Existing cached-comparison run; read only')
    result.add_argument('--output', type=Path, required=True, help='Fresh directory outside source; never overwritten')
    result.add_argument('--mode', choices=MODES, default='selective')
    result.add_argument('--preservation-weight', type=float, default=.01)
    result.add_argument('--updates', type=int, default=100, help='Successful updates, bounded at 200')
    result.add_argument('--prompts', type=int, default=4, help='Fixed training prompts, bounded at 8')
    result.add_argument('--evaluate-every', type=int, default=10)
    result.add_argument('--gradient-every', type=int, default=25)
    result.add_argument('--learning-rate', type=float)
    result.add_argument('--max-grad-norm', type=float)
    result.add_argument('--gradient-steps', type=int, help='Optional truncated-backprop cutoff; sampling schedule stays fixed')
    result.add_argument('--initial-state', type=Path, help='Optional step-zero diagnostic state for exact shared initialization across precision runs')
    result.add_argument('--student-samples', type=int, choices=(2, 4, 8, 16), default=2, help='Student images in each coupled OT problem')
    result.add_argument('--teacher-samples', type=int, choices=(2, 4, 8, 16, 32), help='Maximum real teacher targets per OT problem; default uses every valid image')
    result.add_argument('--precision', choices=('fp16', 'bf16', 'fp32'), help='Explicit numerical ablation; source geometry remains fixed')
    result.add_argument('--checkpointing', choices=('on', 'off'), help='Explicit activation-checkpointing ablation')
    result.add_argument('--strict-numerics', action='store_true', help='Diagnostic reference: disable TF32, use math SDPA and request deterministic algorithms')
    result.add_argument('--check-frozen-update', action='store_true', help='At component-probe updates, additionally measure before/after losses with the unperturbed detached denoising prefix held fixed')
    result.add_argument('--update-scales', type=float, nargs='+', help='Optional distinct scales in (0, 1] along the actual Adam update; requires --check-frozen-update; does not change accepted updates')
    result.add_argument('--trace-gradients', action='store_true', help='Record stage gradient norms at component probe intervals')
    result.add_argument('--save-final-adapter', action='store_true', help='Optional final LoRA only; no optimizer checkpoints')
    return result


def main():
    cli = parser()
    args = cli.parse_args()
    try:
        run(args)
    except Exception as error:
        cli.exit(1, f'Controlled diagnostic failed: {error}\n')


if __name__ == '__main__':
    main()
