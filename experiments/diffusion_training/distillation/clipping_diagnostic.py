"""One-batch clipping counterfactuals from an immutable OT checkpoint.

No training entry point is called. Production's FP32 replay gradient is built
once; each threshold starts from the same adapter and saved AdamW moments.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import random
import re
import time


def fingerprint_state(value):
    """Stable digest of nested optimizer/adapter values, without pickle identity."""
    import torch
    digest = hashlib.sha256()

    def visit(item):
        if isinstance(item, torch.Tensor):
            tensor = item.detach().cpu().contiguous()
            digest.update(f'tensor:{tensor.dtype}:{tuple(tensor.shape)}:'.encode())
            digest.update(tensor.reshape(-1).view(torch.uint8).numpy().tobytes())
        elif isinstance(item, dict):
            digest.update(b'dict:')
            for key in sorted(item, key=lambda key: (type(key).__name__, repr(key))):
                visit(key)
                visit(item[key])
        elif isinstance(item, (tuple, list)):
            digest.update(f'{type(item).__name__}:{len(item)}:'.encode())
            for child in item:
                visit(child)
        else:
            digest.update(json.dumps(item, sort_keys=True, allow_nan=False).encode() + b';')

    visit(value)
    return digest.hexdigest()


def capture_rng(parameters):
    import torch
    return dict(cpu=torch.get_rng_state().clone(), python=random.getstate(),
                cuda=[value.clone() for value in torch.cuda.get_rng_state_all()]
                if any(parameter.is_cuda for parameter in parameters) else None)


def restore_rng(state):
    import torch
    torch.set_rng_state(state['cpu'])
    random.setstate(state['python'])
    if state['cuda'] is not None:
        torch.cuda.set_rng_state_all(state['cuda'])


def build_batch_plan(cfg, prompts, bank, checkpoint_step, sampling_state,
                     prompt_sampling_state):
    """Production's next four prompt draws and all valid ragged-bank images."""
    import torch
    from .prompt_sampling import PromptSampler
    from .teacher_bank import counts, training_samples

    if cfg.accumulation_steps != 4 or cfg.ot_sample_policy != 'match_teacher':
        raise ValueError('This diagnostic requires four prompt groups and match_teacher sampling')
    if type(checkpoint_step) is not int or checkpoint_step < 1:
        raise ValueError('Expected a completed positive checkpoint step')
    actual_counts = counts(bank, feature_key='teacher_features', required=True)
    if len(actual_counts) != len(prompts):
        raise ValueError('Teacher-bank length differs from training prompt count')
    sampler = PromptSampler(len(prompts), cfg.seed, cfg.prompt_sampling)
    sampler.validate_checkpoint(prompt_sampling_state, checkpoint_step, cfg.accumulation_steps)
    rng = torch.Generator(device='cpu')
    rng.set_state(sampling_state.clone())
    plan = []
    for micro in range(cfg.accumulation_steps):
        pid = sampler.draw(checkpoint_step * cfg.accumulation_steps + micro, rng)
        student_count, selection = training_samples(cfg, int(actual_counts[pid]), rng)
        # Identical to prepare.sample_seed, without importing model dependencies.
        seeds = [int.from_bytes(hashlib.sha256(
            f'{cfg.seed}:training-{checkpoint_step}-{micro}:{pid}:{j}'.encode()
        ).digest()[:8], 'little') % (2**63 - 1) for j in range(student_count)]
        plan.append(dict(micro=micro, prompt_id=pid, student_count=student_count,
                         teacher_count=len(selection), teacher_indices=selection.tolist(),
                         student_seeds=seeds))
    return plan


def accumulate_native_replay(parameters, replay, seeds, objective_cotangent,
                             *, accumulation_steps, component_cotangents=None):
    """Native FP32 .backward accumulation plus separate float64 diagnostics.

    Never zero gradients between prompts. Components use autograd.grad and do
    not replace or modify the optimizer's native accumulated .grad tensors.
    """
    import torch
    component_cotangents = component_cotangents or {}
    if not seeds or len(seeds) != objective_cotangent.shape[0] or accumulation_steps < 1:
        raise ValueError('Invalid replay sample count or accumulation')
    totals = {name: [torch.zeros_like(p, device='cpu', dtype=torch.float64)
                     for p in parameters] for name in component_cotangents}
    replayed = []
    for index, seed in enumerate(seeds):
        feature = replay(seed)
        if not torch.isfinite(feature).all():
            raise FloatingPointError('Non-finite replayed feature')
        replayed.append(feature.detach().cpu())
        for name, cotangent in component_cotangents.items():
            value = (feature * cotangent[index:index + 1].to(feature)).sum() / accumulation_steps
            gradients = torch.autograd.grad(value, parameters, retain_graph=True, allow_unused=True)
            for total, gradient in zip(totals[name], gradients):
                if gradient is not None:
                    if not torch.isfinite(gradient).all():
                        raise FloatingPointError(f'Non-finite {name} component gradient')
                    total.add_(gradient.detach().cpu().double())
        native = (feature * objective_cotangent[index:index + 1].to(feature)).sum() / accumulation_steps
        if not torch.isfinite(native):
            raise FloatingPointError('Non-finite native replay objective')
        native.backward()
    return totals, torch.cat(replayed)


def localized_replay(parameters, replay, traced_replay, seeds, objective_cotangent,
                     component_cotangents, *, accumulation_steps, names, preservation_weight):
    """Keep native .grad untraced; measure component adjoints on separate replays.

    Cotangents describe one complete ragged prompt loss. Every returned gradient
    and recorded adjoint includes its production 1/accumulation_steps weight.
    Only one sample graph is resident. The first seed additionally checks each
    traced component against its untraced derivative, not just their sum.
    """
    import torch
    from .probe import (GradientTrace, replay_parameter_gradients, compare_features,
                        compare_parameter_gradients, gradient_statistics,
                        module_gradient_statistics, vector_statistics)

    if not component_cotangents or len(names) != len(parameters):
        raise ValueError('Localization requires named parameters and component cotangents')
    before = [torch.zeros_like(p, device='cpu', dtype=torch.float64) if p.grad is None
              else p.grad.detach().cpu().double().clone() for p in parameters]
    _, native_features = accumulate_native_replay(parameters, replay, seeds, objective_cotangent,
        accumulation_steps=accumulation_steps)
    native_increment = [p.grad.detach().cpu().double() - old if p.grad is not None else -old
                        for p, old in zip(parameters, before)]
    native_hash = fingerprint_state([p.grad for p in parameters])
    cotangents = {key: value / accumulation_steps for key, value in component_cotangents.items()}
    first_cotangents = {key: value[:1] for key, value in cotangents.items()}
    first_reference, first_features, _ = replay_parameter_gradients(
        replay, seeds[:1], first_cotangents, parameters)
    all_components, traced_features, stages, first_check = {}, [], [], None
    for start, stop in ((0, 1), (1, len(seeds))):
        if start == stop:
            continue
        trace = GradientTrace()
        def traced(seed):
            return traced_replay(seed, trace)
        gradients, features, evidence = replay_parameter_gradients(traced, seeds[start:stop],
            {key: value[start:stop] for key, value in cotangents.items()}, parameters, trace=trace)
        stages.extend(evidence['stage_gradients'])
        traced_features.append(features)
        if start == 0:
            first_check = dict(seed=seeds[0], features=compare_features(first_features, features),
                gradients=compare_parameter_gradients(first_reference, gradients),
                scope='First student seed; same full-bank cotangents and production prompt weight')
        for key, values in gradients.items():
            if key not in all_components:
                all_components[key] = values
            else:
                for total, value in zip(all_components[key], values):
                    total.add_(value)
    if fingerprint_state([p.grad for p in parameters]) != native_hash:
        raise ValueError('Diagnostic VJPs modified the native accumulated gradient')
    combined = [t + preservation_weight * p for t, p in
                zip(all_components['transport'], all_components['preservation'])]
    sum_check = compare_parameter_gradients({'combined': native_increment}, {'combined': combined})
    feature_stats = {key: vector_statistics([value]) for key, value in cotangents.items()}
    feature_stats['weighted_preservation'] = vector_statistics(
        [preservation_weight * cotangents['preservation']])
    parameter_stats = {key: vector_statistics(value) for key, value in all_components.items()}
    parameter_stats['weighted_preservation'] = dict(
        l2=preservation_weight * parameter_stats['preservation']['l2'],
        max_abs=preservation_weight * parameter_stats['preservation']['max_abs'])
    modules = module_gradient_statistics(names, all_components)
    for module in modules.values():
        module['fraction_of_parameter_gradient_squared_norm'] = {
            key: (value / parameter_stats[key]['l2']) ** 2 if parameter_stats[key]['l2'] else None
            for key, value in module['norms'].items()}
    for row in stages:
        elements = math.prod(row['shape'])
        row['elements'] = elements
        row['value_rms'] = row['value_l2'] / math.sqrt(elements) if elements and row['value_l2'] is not None else None
        for gradient in row['gradients'].values():
            gradient['rms'] = gradient['l2'] / math.sqrt(elements) if elements and gradient['l2'] is not None else None
        if 'preservation' in row['gradients']:
            raw = row['gradients']['preservation']
            row['gradients']['weighted_preservation'] = {
                key: (value * preservation_weight if key in ('l2', 'max_abs', 'rms') and value is not None else value)
                for key, value in raw.items()}
    checks = [first_check['features'], *first_check['gradients'].values(), *sum_check.values()]
    forward_check = compare_features(native_features, torch.cat(traced_features))
    checks.append(forward_check)
    report = dict(production_prompt_weight=1 / accumulation_steps,
        feature_cotangent_norms=feature_stats, parameter_gradient_norms=parameter_stats,
        parameter_to_feature_cotangent_norm_ratio={key:
            parameter_stats[key]['l2'] / value['l2'] if value['l2'] else None
            for key, value in feature_stats.items()},
        components=gradient_statistics(all_components['transport'], all_components['preservation'], preservation_weight),
        lora_modules=modules, first_seed_trace_on_off=first_check,
        traced_sum_vs_native_prompt_increment=sum_check, traced_features_vs_native=forward_check,
        checks_status='severe' if any(item['status'] == 'severe' for item in checks) else
                      'warning' if any(item['status'] == 'warning' for item in checks) else 'within_tolerance',
        stages=stages,
        interpretation='Adjoints include the production prompt weight. Norm ratios describe this cotangent in different coordinate spaces, not a universal condition number. Native .grad comes only from untraced backward. Prompt-increment subtraction can include FP32 accumulation rounding.')
    return all_components, native_features, report, first_reference


def _metrics(values):
    result = dict(values)
    if not result or any(type(value) not in (int, float) or not math.isfinite(value)
                         for value in result.values()):
        raise ValueError('Measurement must contain finite scalar metrics')
    return result


def run_clipping_branches(parameters, optimizer_state, raw_gradients, thresholds,
                          measure, *, component_gradients=None, before_metrics=None,
                          on_branch=None, update_scales=None):
    """Independent one-step AdamW continuations; restore caller state on exit."""
    import torch
    from .probe import parameter_update_statistics

    parameters, thresholds = list(parameters), list(thresholds)
    if (not parameters or len(parameters) != len(raw_gradients) or not thresholds
            or any(not math.isfinite(value) or value <= 0 for value in thresholds)
            or len(set(thresholds)) != len(thresholds)):
        raise ValueError('Expected matching parameters/gradients and unique positive thresholds')
    groups = optimizer_state.get('param_groups', [])
    if len(groups) != 1 or len(groups[0]['params']) != len(parameters):
        raise ValueError('Expected the production single AdamW parameter group in saved order')
    if not any(gradient is not None for gradient in raw_gradients):
        raise ValueError('No native gradients were computed')
    if update_scales is not None:
        from .controlled_diagnostic import validated_update_scales
        update_scales = validated_update_scales(update_scales)
        if 1. not in thresholds or not component_gradients or 'combined' not in component_gradients:
            raise ValueError('Update-scale checks require threshold 1 and combined component gradients')
    for parameter, gradient in zip(parameters, raw_gradients):
        if gradient is not None and (gradient.shape != parameter.shape
                                     or gradient.dtype != parameter.dtype
                                     or not torch.isfinite(gradient).all()):
            raise ValueError('Native gradients must be finite and match parameter shape/dtype')
    original = [p.detach().clone() for p in parameters]
    original_grads = [None if p.grad is None else p.grad.detach().clone() for p in parameters]
    rng_state = capture_rng(parameters)
    pristine = copy.deepcopy(optimizer_state)
    pristine_hash = fingerprint_state(pristine)
    before = [p.detach().cpu().double().clone() for p in parameters]
    results = []
    try:
        restore_rng(rng_state)
        baseline = _metrics(before_metrics if before_metrics is not None else measure())
        for index, threshold in enumerate(thresholds + thresholds[:1]):
            with torch.no_grad():
                for parameter, saved in zip(parameters, original):
                    parameter.copy_(saved)
            # A new deep copy for EVERY load prevents same-device state aliasing.
            optimizer = torch.optim.AdamW(parameters)
            optimizer.load_state_dict(copy.deepcopy(pristine))
            optimizer.zero_grad(set_to_none=True)
            restore_rng(rng_state)
            for parameter, gradient in zip(parameters, raw_gradients):
                parameter.grad = None if gradient is None else gradient.detach().to(parameter).clone()
            norm = float(torch.nn.utils.clip_grad_norm_(parameters, threshold, error_if_nonfinite=True))
            post_norm = math.sqrt(sum(float(p.grad.detach().double().square().sum())
                                      for p in parameters if p.grad is not None))
            optimizer.step()
            if any(not torch.isfinite(p).all() for p in parameters):
                raise FloatingPointError('Non-finite parameter after counterfactual AdamW step')
            displacement = parameter_update_statistics(before, parameters, component_gradients)
            parameter_hash = fingerprint_state([p.detach() for p in parameters])
            updated_state = optimizer.state_dict()
            optimizer_hash = fingerprint_state(updated_state)
            restore_rng(rng_state)
            after = _metrics(measure())
            if set(after) != set(baseline):
                raise ValueError('Before and after metric keys differ')
            entry = dict(threshold=float(threshold), repeat=index == len(thresholds),
                         grad_norm_before=norm, grad_norm_after=post_norm,
                         clipping_factor=min(1., threshold / (norm + 1e-6)),
                         parameter_update=displacement, parameter_sha256=parameter_hash,
                         optimizer_sha256=optimizer_hash,
                         optimizer_steps=sorted({float(state['step']) for state in updated_state['state'].values()
                                                 if 'step' in state}),
                         before=baseline, after=after,
                         changes={name: after[name] - value for name, value in baseline.items()})
            if update_scales is not None and threshold == 1. and not entry['repeat']:
                from .controlled_diagnostic import actual_update_scale_checks
                predictions = {}
                for name, change in displacement['first_order_loss_changes'].items():
                    metric = {'combined': 'objective', 'negative_reward': 'pickscore'}.get(name, name)
                    if metric in baseline:
                        predictions[metric] = -change if name == 'negative_reward' else change
                restore_rng(rng_state)
                entry['update_scale_check'] = actual_update_scale_checks(parameters, before, measure,
                    baseline, after, predictions, update_scales)
                if (fingerprint_state([p.detach() for p in parameters]) != parameter_hash
                        or fingerprint_state(optimizer.state_dict()) != optimizer_hash):
                    raise ValueError('Update-scale checks changed the accepted branch state')
            if fingerprint_state(pristine) != pristine_hash:
                raise RuntimeError('Pristine optimizer snapshot changed during a branch')
            results.append(entry)
            if on_branch:
                on_branch(entry)
        first, repeated = results[0], results[-1]
        check = dict(parameter_exact=first['parameter_sha256'] == repeated['parameter_sha256'],
                     optimizer_exact=first['optimizer_sha256'] == repeated['optimizer_sha256'],
                     metrics_close=all(math.isclose(first['after'][key], repeated['after'][key],
                                                   rel_tol=1e-6, abs_tol=1e-7) for key in first['after']))
        check['passed'] = all(check.values())
        return dict(branches=results, repeat_check=check, optimizer_source_sha256=pristine_hash,
                    baseline=baseline)
    finally:
        with torch.no_grad():
            for parameter, saved, grad in zip(parameters, original, original_grads):
                parameter.copy_(saved)
                parameter.grad = grad
        restore_rng(rng_state)


def _write_report(path, report):
    pending = path.with_suffix('.tmp')
    pending.write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    pending.replace(path)


def _progress(stage, **values):
    print('CLIPPING_DIAGNOSTIC_PROGRESS ' + json.dumps(dict(stage=stage, **values)), flush=True)


def _load_inputs(args):
    import torch
    from .config import Config, fingerprint, protocol, read_prompts
    from .integrity import digest, verify_geometry_receipt, verify_receipt

    source, checkpoint, output = (path.resolve() for path in (args.source, args.checkpoint, args.output))
    if not checkpoint.is_relative_to(source) or checkpoint == source:
        raise ValueError('Checkpoint must be an explicit directory inside the source training run')
    if any(output.is_relative_to(path) or path.is_relative_to(output) for path in (source, checkpoint)):
        raise ValueError('Diagnostic output must not overlap source or checkpoint')
    if output.exists():
        raise ValueError('Diagnostic output must be a fresh directory')
    cfg = Config.load(source / 'train-config.json')
    if (cfg.precision != 'fp32' or cfg.gradient_steps != cfg.student_steps
            or cfg.accumulation_steps != 4 or cfg.teacher_source != 'cached_comparisons'
            or not cfg.variable_teacher_samples or cfg.ot_sample_policy != 'match_teacher'):
        raise ValueError('Requires FP32, full-step derivatives, four prompt groups and variable cached match_teacher banks')
    if (source / 'dpo-config.json').exists():
        raise ValueError('This diagnostic applies to OT checkpoints, not DPO')
    for name in ('student_revision', 'pickscore_revision', 'processor_revision'):
        if not re.fullmatch('[0-9a-f]{40}', getattr(cfg, name)):
            raise ValueError(f'{name} must be a pinned offline model revision')
    verify_geometry_receipt(source, cfg)
    verify_receipt(checkpoint, 'checkpoint-integrity.json', required=(
        'pytorch_lora_weights.safetensors', 'training-state.pt', 'config.json'), allow_missing=False)
    prompts = read_prompts(source / 'train-prompts.jsonl')
    saved_protocol = json.loads((source / 'protocol.json').read_text())
    if saved_protocol != protocol(cfg, prompts):
        raise ValueError('Saved source protocol differs from the training configuration')
    state = torch.load(checkpoint / 'training-state.pt', map_location='cpu', weights_only=True)
    receipt = json.loads((checkpoint / 'checkpoint-integrity.json').read_text())
    step = state.get('step')
    if type(step) is not int or not 1 <= step <= cfg.updates or receipt.get('step') != step:
        raise ValueError('Checkpoint state/receipt step mismatch')
    if checkpoint.name != f'checkpoint-{step:06d}':
        raise ValueError('Checkpoint directory does not match its saved step')
    saved_cfg = Config(**state['config']).to_dict()
    if Config.load(checkpoint / 'config.json').to_dict() != saved_cfg:
        raise ValueError('Checkpoint config file differs from its saved training state')
    if any(saved_cfg[key] != value for key, value in cfg.to_dict().items()
           if key not in ('updates', 'checkpoint_every')):
        raise ValueError('Checkpoint configuration differs from source')
    if state.get('geometry_hash') != digest(source / 'geometry.pt'):
        raise ValueError('Checkpoint geometry hash differs from source')
    if state.get('scaler'):
        raise ValueError('Expected disabled FP32 scaler state')
    bank = torch.load(source / 'geometry.pt', map_location='cpu', weights_only=True)
    if bank['protocol_hash'] != fingerprint(saved_protocol):
        raise ValueError('Geometry bank protocol mismatch')
    rows = [json.loads(line) for line in (source / 'data/comparisons.jsonl').read_text().splitlines() if line.strip()]
    training = [row for row in rows if row.get('split') == 'train']
    if [row['prompt'] for row in training] != prompts or [row['prompt_id'] for row in training] != list(range(len(prompts))):
        raise ValueError('Training prompt/manifest ordering mismatch')
    if digest(source / 'data/comparisons.jsonl') != cfg.comparison_manifest_sha256:
        raise ValueError('Comparison manifest differs from configuration')
    plan = build_batch_plan(cfg, prompts, bank, step, state['rng'], state.get('prompt_sampling_state'))
    from .teacher_bank import counts
    actual_counts = counts(bank, feature_key='teacher_features', required=True)
    if any(len(row['images']) != int(count) for row, count in zip(training, actual_counts)):
        raise ValueError('Manifest image counts differ from ragged teacher bank')
    required = ['train-config.json', 'protocol.json', 'train-prompts.jsonl', 'geometry.pt',
                'geometry-integrity.json', 'comparison-features.pt', 'data/comparisons.jsonl',
                'trainable-parameters.json']
    if cfg.strict_numerics:
        required.append('numerics-geometry.json')
    frozen = {str(source / name): digest(source / name) for name in required}
    frozen.update({str(checkpoint / name): digest(checkpoint / name) for name in (
        'training-state.pt', 'pytorch_lora_weights.safetensors', 'config.json', 'checkpoint-integrity.json')})
    return source, checkpoint, output, cfg, prompts, state, bank, plan, frozen


def run(args):
    import torch
    from .integrity import digest
    from .numerics import strict_numerics, numerics_settings

    thresholds = list(args.thresholds)
    if (not thresholds or len(thresholds) > 6 or len(set(thresholds)) != len(thresholds)
            or any(not math.isfinite(value) or value <= 0 for value in thresholds)):
        raise ValueError('Provide one to six unique finite positive clipping thresholds')
    localize = bool(getattr(args, 'localize_gradients', False))
    update_scales = getattr(args, 'update_scales', None)
    difference_eps = getattr(args, 'finite_difference_eps', None)
    suffix_steps = getattr(args, 'suffix_gradient_steps', None)
    compare_checkpointing = bool(getattr(args, 'compare_checkpointing', False))
    if (localize or update_scales) and args.skip_component_gradients:
        raise ValueError('Localization/update-scale checks require component gradients')
    if (difference_eps or suffix_steps or compare_checkpointing or getattr(args, 'diagnostic_prompt', None) is not None) and not localize:
        raise ValueError('Additional derivative checks require --localize-gradients')
    if difference_eps is not None and (not difference_eps or len(difference_eps) > 4
            or len(set(difference_eps)) != len(difference_eps)
            or any(not math.isfinite(x) or x <= 0 for x in difference_eps)):
        raise ValueError('Provide one to four distinct positive finite difference epsilons')
    if update_scales is not None:
        from .controlled_diagnostic import validated_update_scales
        update_scales = validated_update_scales(update_scales)
        if len(update_scales) > 6 or 1. not in thresholds:
            raise ValueError('Use at most six update scales and include clipping threshold 1')
    source, checkpoint, output, cfg, prompts, state, bank, plan, frozen = _load_inputs(args)
    diagnostic_prompt = getattr(args, 'diagnostic_prompt', None)
    if diagnostic_prompt is None:
        diagnostic_prompt = plan[0]['prompt_id']
    if diagnostic_prompt not in {item['prompt_id'] for item in plan}:
        raise ValueError('Diagnostic prompt must be one of the four saved next-batch prompts')
    if suffix_steps is not None and (not suffix_steps or len(suffix_steps) > 6
            or len(set(suffix_steps)) != len(suffix_steps)
            or any(type(x) is not int or not 1 <= x <= cfg.student_steps for x in suffix_steps)):
        raise ValueError('Suffix lengths must be distinct integers within the saved sampling schedule')
    output.mkdir(parents=True, exist_ok=False)
    report_path = output / 'report.json'
    started = time.monotonic()
    code_files = ('clipping_diagnostic.py', 'models.py', 'precision.py', 'train.py', 'prepare.py',
                  'transport.py', 'config.py', 'numerics.py', 'probe.py', 'integrity.py',
                  'teacher_bank.py', 'prompt_sampling.py')
    if update_scales is not None:
        code_files += ('controlled_diagnostic.py',)
    report = dict(schema_version=1, status='running', source=str(source), checkpoint=str(checkpoint),
                  source_step=state['step'], counterfactual_update=state['step'] + 1,
                  beyond_configured_budget=state['step'] >= cfg.updates,
                  source_configuration=cfg.to_dict(), thresholds=thresholds, batch_plan=plan,
                  source_sha256=frozen, code_sha256={name: digest(Path(__file__).with_name(name)) for name in code_files},
                  native_gradient='FP32 production-order replay .backward, mean across four prompt groups; cached once',
                  components_measured=not args.skip_component_gradients, branches=[],
                  limitations=[
                      'One fixed training batch and one counterfactual AdamW step per threshold; no held-out quality claim.',
                      'All branches inherit moments produced using the original clipping threshold; this does not compare training from initialization.',
                      'Component VJPs accumulate in CPU float64 for diagnostics only; the optimizer uses native FP32 accumulated gradients.',
                      'Runtime GPU and library versions are recorded; different hardware can differ numerically from the original training job.',
                      'No original training output, checkpoint, configuration or job is changed; diagnostic updates are never promoted to training.',
                      'A smaller same-batch loss or larger reward gain does not establish a better generalization or long-run clipping policy.'])
    if localize:
        report['gradient_localization'] = dict(prompts=[], diagnostic_prompt=diagnostic_prompt,
            derivative_validation='manual_review_required',
            scope='All four actual prompt banks; traced diagnostics cannot replace the native untraced optimizer gradient',
            finite_difference_eps=difference_eps, suffix_gradient_steps=suffix_steps,
            compare_checkpointing=compare_checkpointing)
    if update_scales is not None:
        report['update_scales'] = update_scales
    _write_report(report_path, report)
    try:
        os.environ.update(HF_HUB_OFFLINE='1', HF_DATASETS_OFFLINE='1', TRANSFORMERS_OFFLINE='1',
                          HF_HUB_DISABLE_TELEMETRY='1')
        with strict_numerics(cfg.strict_numerics) as policy:
            from peft import get_peft_model_state_dict, set_peft_model_state_dict
            from .models import StudentSampler, PickScoreFeatures, require_cuda
            from .transport import Transport, preservation
            from .probe import (compare_features, gradient_alignment, gradient_statistics, compare_parameter_gradients,
                replay_parameter_gradients, feature_loss_checks, fixed_cotangent_checks)
            require_cuda(cfg)
            torch.manual_seed(cfg.seed)
            torch.cuda.manual_seed_all(cfg.seed)
            student, features = StudentSampler(cfg, trainable=True), PickScoreFeatures(cfg)
            params = student.parameters()
            names = [name for name, p in student.pipe.unet.named_parameters() if p.requires_grad]
            expected_names = json.loads((source / 'trainable-parameters.json').read_text())['names']
            if names != expected_names or any(p.dtype != torch.float32 for p in params):
                raise ValueError('Trainable parameter order or dtype differs from production')
            expected_adapter = state['adapter']
            fresh = get_peft_model_state_dict(student.pipe.unet)
            if set(fresh) != set(expected_adapter) or any(fresh[key].shape != value.shape or value.dtype != torch.float32
                                                       for key, value in expected_adapter.items()):
                raise ValueError('Saved adapter keys/shapes/dtypes differ from the constructed model')
            set_peft_model_state_dict(student.pipe.unet, expected_adapter, adapter_name='default')
            installed = get_peft_model_state_dict(student.pipe.unet)
            if any(not torch.equal(installed[key].detach().cpu(), value) for key, value in expected_adapter.items()):
                raise ValueError('Saved adapter did not restore exactly')
            optimizer_group = state['optimizer']['param_groups']
            if (len(optimizer_group) != 1 or optimizer_group[0]['lr'] != cfg.learning_rate
                    or optimizer_group[0]['weight_decay'] != 0):
                raise ValueError('Saved optimizer differs from production AdamW settings')
            if not state['optimizer']['state'] or any(float(item['step']) != state['step']
                                                      for item in state['optimizer']['state'].values()):
                raise ValueError('Saved Adam moment step counters differ from checkpoint')
            geometry = {name: bank[name].to('cuda') for name in ('U', 'root')}
            if localize:
                u = geometry['U'].detach().double()
                orthogonality = u.T @ u - torch.eye(u.shape[1], device=u.device, dtype=u.dtype)
                report['gradient_localization']['subspace_orthogonality'] = dict(
                    max_abs=float(orthogonality.abs().max()), frobenius=float(orthogonality.norm()),
                    note='Measured U-transpose-U minus identity; relevant to projector and feature-gradient norm interpretations')
            transport = Transport(cfg.epsilon)
            cache = []
            for item in plan:
                pid = item['prompt_id']
                cache.append(dict(plan=item, conditioning=student.conditioning(prompts[pid]).cpu(),
                                  text=features.encode_text([prompts[pid]]).cpu(),
                                  target=bank['teacher_features'][pid, item['teacher_indices']].clone()))
            if len(state['cuda_rng']) != torch.cuda.device_count():
                raise ValueError('Saved CUDA RNG device count differs from diagnostic allocation')
            torch.set_rng_state(state['torch_rng'])
            torch.cuda.set_rng_state_all(state['cuda_rng'])
            gradient_rng = capture_rng(params)
            report['runtime'] = dict(gpu=torch.cuda.get_device_name(0),
                gpu_memory_gib=torch.cuda.get_device_properties(0).total_memory / 2**30,
                torch=torch.__version__, cuda=torch.version.cuda,
                packages={name: importlib.metadata.version(name) for name in ('diffusers', 'transformers', 'peft', 'geomloss')},
                slurm_job_id=os.environ.get('SLURM_JOB_ID'), slurm_node=os.environ.get('SLURMD_NODENAME'),
                numerical_policy=policy, effective=numerics_settings())
            _write_report(report_path, report)

            def values(x, entry):
                pid = entry['plan']['prompt_id']
                original, target, text = (entry[name].to(x.device) for name in ('original', 'target', 'text'))
                matching = transport(x[None], target[None], geometry, torch.tensor([pid], device=x.device))
                regularizer = preservation(x, original, geometry['U'])
                score = features.score(x, text).mean()
                return dict(transport=matching, preservation=regularizer,
                            weighted_preservation=cfg.preservation_weight * regularizer,
                            objective=matching + cfg.preservation_weight * regularizer,
                            pickscore=score, original_pickscore=features.score(original, text).mean(),
                            pickscore_gain=score - features.score(original, text).mean(),
                            projected_drift_squared=((x - original) @ geometry['U']).square().sum(-1).mean())

            baseline, component_totals, replay_checks = {}, {}, []
            for parameter in params:
                parameter.grad = None
            torch.cuda.reset_peak_memory_stats()
            for index, entry in enumerate(cache):
                item, conditioning = entry['plan'], entry['conditioning'].to('cuda')
                current, original = [], []
                with torch.no_grad():
                    for seed in item['student_seeds']:
                        noise = student.noise(seed)
                        with student.original():
                            original.append(features.encode_images(student.sample(noise, conditioning)))
                        current.append(features.encode_images(student.sample(noise, conditioning)))
                entry['original'] = torch.cat(original).detach().cpu()
                x = torch.cat(current).detach().requires_grad_(True)
                losses = values(x, entry)
                for name, value in losses.items():
                    number = float(value.detach())
                    if not math.isfinite(number):
                        raise FloatingPointError(f'Non-finite baseline {name}')
                    baseline[name] = baseline.get(name, 0.) + number / cfg.accumulation_steps
                native = torch.autograd.grad(losses['objective'], x, retain_graph=not args.skip_component_gradients)[0].detach()
                cotangents = {}
                if not args.skip_component_gradients:
                    components = dict(transport=losses['transport'], preservation=losses['preservation'],
                                      negative_reward=-losses['pickscore'])
                    for component_index, (name, loss) in enumerate(components.items()):
                        cotangents[name] = torch.autograd.grad(loss, x, retain_graph=component_index < len(components) - 1)[0].detach()
                def replay(seed):
                    return features.encode_images(student.sample(student.noise(seed), conditioning, cfg.gradient_steps))
                if localize:
                    def traced_replay(seed, trace):
                        return features.encode_images(student.sample(student.noise(seed), conditioning,
                            cfg.gradient_steps, trace=trace), trace=trace)
                    components, replayed, localized, first_reference = localized_replay(params, replay, traced_replay,
                        item['student_seeds'], native, cotangents, accumulation_steps=cfg.accumulation_steps,
                        names=names, preservation_weight=cfg.preservation_weight)
                    localized.update(prompt_id=item['prompt_id'], micro=index,
                        teacher_images=item['teacher_count'], student_images=item['student_count'])
                    stage_path = output / f'gradient-stages-micro-{index}-prompt-{item["prompt_id"]:06d}.json'
                    _write_report(stage_path, dict(prompt_id=item['prompt_id'], stages=localized.pop('stages')))
                    localized['stage_file'] = stage_path.name
                    localized['stage_sha256'] = digest(stage_path)
                    report['gradient_localization']['prompts'].append(localized)
                    _write_report(report_path, report)
                    if localized['checks_status'] == 'severe':
                        raise ValueError('Severe traced/untraced derivative mismatch; native gradient was not replaced')
                    def prompt_losses(value):
                        measured = values(value, entry)
                        return dict(transport=measured['transport'], preservation=measured['preservation'],
                                    negative_reward=-measured['pickscore'])
                    localized['feature_loss_checks'] = feature_loss_checks(x.detach(), prompt_losses,
                        cotangents, [.1, .03, .01])
                    if item['prompt_id'] == diagnostic_prompt:
                        first_seed = item['student_seeds'][0]
                        first_cotangents = {key: value[:1] / cfg.accumulation_steps for key, value in cotangents.items()}
                        if compare_checkpointing:
                            def alternate(seed):
                                other = not cfg.activation_checkpointing
                                return features.encode_images(student.sample(student.noise(seed), conditioning,
                                    cfg.gradient_steps, checkpointing=other), checkpointing=other)
                            try:
                                other_grads, other_features, _ = replay_parameter_gradients(alternate,
                                    [first_seed], first_cotangents, params)
                                localized['checkpointing_comparison'] = dict(status='measured', seed=first_seed,
                                    scope='First image VJP of this full prompt loss; does not certify all images',
                                    reference=cfg.activation_checkpointing, compared=not cfg.activation_checkpointing,
                                    features=compare_features(replayed[:1], other_features),
                                    gradients=compare_parameter_gradients(first_reference, other_grads))
                                del other_grads, other_features
                            except torch.cuda.OutOfMemoryError:
                                localized['checkpointing_comparison'] = dict(status='unavailable_out_of_memory',
                                    scope='No checkpoint-off derivative conclusion; settings were not changed')
                                torch.cuda.empty_cache()
                        if suffix_steps:
                            localized['suffix_gradient_comparison'] = []
                            for steps in suffix_steps:
                                if steps == cfg.gradient_steps:
                                    shorter_grads, shorter_features = first_reference, replayed[:1]
                                else:
                                    def shorter(seed):
                                        return features.encode_images(student.sample(student.noise(seed), conditioning, steps))
                                    shorter_grads, shorter_features, _ = replay_parameter_gradients(shorter,
                                        [first_seed], first_cotangents, params)
                                localized['suffix_gradient_comparison'].append(dict(gradient_steps=steps,
                                    seed=first_seed, features=compare_features(replayed[:1], shorter_features),
                                    gradients=compare_parameter_gradients(first_reference, shorter_grads),
                                    interpretation='Same complete forward trajectory, deliberately different truncated derivative; gradient differences are not a correctness failure'))
                                del shorter_grads, shorter_features
                        if difference_eps:
                            base = replayed.to(x.device)
                            def fixed_features():
                                result = []
                                for seed in item['student_seeds']:
                                    with torch.enable_grad():
                                        feature = replay(seed)
                                    result.append(feature.detach())
                                    del feature
                                return torch.cat(result)
                            localized['fixed_cotangent_base_features'] = compare_features(base, fixed_features())
                            if localized['fixed_cotangent_base_features']['status'] == 'severe':
                                raise ValueError('Finite-difference base forward differs from native replay')
                            localized['fixed_cotangent_checks'] = fixed_cotangent_checks(params, fixed_features,
                                base, {key: value / cfg.accumulation_steps for key, value in cotangents.items()},
                                components, difference_eps)
                            localized['fixed_cotangent_scope'] = 'One full ragged prompt contribution (weight 1/4), full ten-step derivative, fixed complete noise/conditioning/target inputs'
                    del first_reference
                    _write_report(report_path, report)
                else:
                    components, replayed = accumulate_native_replay(params, replay, item['student_seeds'], native,
                        accumulation_steps=cfg.accumulation_steps, component_cotangents=cotangents)
                check = compare_features(x.detach().cpu(), replayed)
                replay_checks.append(dict(micro=index, **check))
                if check['status'] == 'severe':
                    raise ValueError('Replay features differ severely from the native first pass')
                for name, gradients in components.items():
                    if name not in component_totals:
                        component_totals[name] = gradients
                    else:
                        for total, gradient in zip(component_totals[name], gradients):
                            total.add_(gradient)
                del x, current, original, losses, native, cotangents, replayed
                _progress('native_gradient', prompt_group=index + 1, prompt_groups=len(cache),
                          teacher_images=item['teacher_count'], elapsed_seconds=time.monotonic() - started)
            raw = [None if p.grad is None else p.grad.detach().cpu().clone() for p in params]
            raw_for_diagnostics = [torch.zeros_like(p, device='cpu', dtype=torch.float64) if grad is None
                                   else grad.double() for p, grad in zip(params, raw)]
            report['native_gradient_sha256'] = fingerprint_state(raw)
            report['replay_checks'] = replay_checks
            if component_totals:
                report['component_gradients'] = gradient_statistics(component_totals['transport'],
                    component_totals['preservation'], cfg.preservation_weight)
                summed = [t + cfg.preservation_weight * p for t, p in
                          zip(component_totals['transport'], component_totals['preservation'])]
                report['component_sum_vs_native'] = compare_parameter_gradients(
                    {'combined': raw_for_diagnostics}, {'combined': summed})
                if report['component_sum_vs_native']['combined']['status'] == 'severe':
                    raise ValueError('Component-gradient sum differs severely from native accumulation')
                component_totals['combined'] = raw_for_diagnostics
                report['component_alignment'] = gradient_alignment(component_totals)
            _write_report(report_path, report)

            def measure():
                measured = {}
                with torch.no_grad():
                    for entry in cache:
                        conditioning = entry['conditioning'].to('cuda')
                        x = torch.cat([features.encode_images(student.sample(student.noise(seed), conditioning))
                                       for seed in entry['plan']['student_seeds']])
                        for name, value in values(x, entry).items():
                            measured[name] = measured.get(name, 0.) + float(value) / cfg.accumulation_steps
                return measured

            def branch_finished(entry):
                report['branches'].append(entry)
                report['seconds'] = time.monotonic() - started
                _write_report(report_path, report)
                _progress('branch_complete', threshold=entry['threshold'], repeat=entry['repeat'],
                          objective_change=entry['changes']['objective'],
                          pickscore_change=entry['changes']['pickscore'], elapsed_seconds=report['seconds'])

            restore_rng(gradient_rng)
            result = run_clipping_branches(params, state['optimizer'], raw, thresholds, measure,
                component_gradients=component_totals or None, before_metrics=baseline, on_branch=branch_finished,
                update_scales=update_scales)
            report.update(result)
            report['runtime']['peak_cuda_gib'] = torch.cuda.max_memory_allocated() / 2**30
            if not result['repeat_check']['passed']:
                raise ValueError('Repeated threshold failed adapter/optimizer/metric reproducibility checks')
        report['source_unchanged'] = all(digest(path) == checksum for path, checksum in frozen.items())
        if not report['source_unchanged']:
            raise ValueError('A frozen source or checkpoint changed during the diagnostic')
        report['code_unchanged'] = all(digest(Path(__file__).with_name(name)) == checksum
                                       for name, checksum in report['code_sha256'].items())
        if not report['code_unchanged']:
            raise ValueError('Imported diagnostic/scientific code changed during the diagnostic')
        report['status'] = 'complete'
        _progress('complete', elapsed_seconds=time.monotonic() - started)
    except BaseException as error:
        report.update(status='failed', error=f'{type(error).__name__}: {error}')
        raise
    finally:
        report['seconds'] = time.monotonic() - started
        _write_report(report_path, report)
    return report


def parser():
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument('--source', type=Path, required=True)
    result.add_argument('--checkpoint', type=Path, required=True, help='Explicit immutable OT checkpoint inside source')
    result.add_argument('--output', type=Path, required=True, help='Fresh directory outside source')
    result.add_argument('--thresholds', type=float, nargs='+', default=[1., 5., 10.])
    result.add_argument('--skip-component-gradients', action='store_true',
                        help='Omit extra diagnostic VJPs; native gradient and all actual Adam branches are still measured')
    result.add_argument('--localize-gradients', action='store_true',
                        help='Profile all four ragged prompt banks with separate traced VJPs; native backward stays untraced')
    result.add_argument('--update-scales', type=float, nargs='+',
                        help='Optional fractions of the actual threshold-1 Adam displacement, evaluated on the same four prompts')
    result.add_argument('--diagnostic-prompt', type=int,
                        help='One of the saved four prompt IDs for optional deeper checks; defaults to the first')
    result.add_argument('--compare-checkpointing', action='store_true',
                        help='Compare checkpointing on/off on the first seed of the diagnostic prompt')
    result.add_argument('--suffix-gradient-steps', type=int, nargs='+',
                        help='Compare deliberate truncated derivatives on one fixed seed; preserves the full forward trajectory')
    result.add_argument('--finite-difference-eps', type=float, nargs='+',
                        help='Optional bounded fixed-cotangent differences for one complete ragged prompt; up to four epsilons')
    return result


def main():
    cli = parser()
    args = cli.parse_args()
    try:
        run(args)
    except Exception as error:
        cli.exit(1, f'Clipping diagnostic failed: {error}\n')


if __name__ == '__main__':
    main()
