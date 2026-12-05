"""Read-only fixed-training-prompt checks of LoRA initialization and gradient replay."""
import argparse
from dataclasses import replace
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import re
import sys
import time

import torch


THRESHOLDS = dict(warning_max_abs=1e-4, warning_relative_l2=1e-3,
                  severe_max_abs=1e-2, severe_relative_l2=1e-2)


def require_finite(value, label):
    if not torch.isfinite(value).all():
        raise FloatingPointError(f'Non-finite {label}; do not interpret the probe gradient ratios')


def compare_features(reference, actual):
    if reference.shape != actual.shape:
        raise ValueError('Feature shapes differ between fixed-noise passes')
    reference, actual = reference.detach().cpu().double(), actual.detach().cpu().double()
    require_finite(reference, 'reference features')
    require_finite(actual, 'compared features')
    difference = actual - reference
    absolute = float(difference.abs().max())
    relative = float(difference.norm() / reference.norm().clamp_min(1e-12))
    severe = absolute > THRESHOLDS['severe_max_abs'] and relative > THRESHOLDS['severe_relative_l2']
    warning = absolute > THRESHOLDS['warning_max_abs'] and relative > THRESHOLDS['warning_relative_l2']
    return dict(max_abs=absolute, relative_l2=relative,
                status='severe' if severe else 'warning' if warning else 'within_tolerance')


def component_feature_gradients(features, loss_function):
    """Differentiate each complete multi-image loss before individual replay."""
    current = features.detach().requires_grad_(True)
    losses = loss_function(current)
    gradients, values = {}, {}
    for index, (name, loss) in enumerate(losses.items()):
        if loss.ndim != 0:
            raise ValueError(f'{name} loss must be scalar')
        require_finite(loss, f'{name} loss')
        gradient = torch.autograd.grad(loss, current, retain_graph=index + 1 < len(losses))[0]
        require_finite(gradient, f'{name} feature gradient')
        gradients[name], values[name] = gradient.detach(), float(loss.detach())
    return values, gradients


class ScaleOverflow(FloatingPointError):
    pass


def replay_parameter_gradients(sample_features, seeds, cotangents, parameters,
                               *, initial_scale=1.0, max_retries=0, trace=None):
    """Separate VJPs with one sample graph resident; never create an optimizer.

    Explicit power-of-two scaling protects fp16 intermediate backward values.
    Each component is arithmetically unscaled and accumulated on CPU in float64.
    A non-finite attempt is discarded in full and retried with identical RNGs.
    """
    parameters = list(parameters)
    if not parameters or not all(parameter.requires_grad for parameter in parameters):
        raise ValueError('Expected nonempty trainable parameters')
    if not math.isfinite(initial_scale) or initial_scale <= 0 or max_retries < 0:
        raise ValueError('Invalid diagnostic loss scale or retry bound')
    if not seeds or not cotangents or any(value.shape[0] != len(seeds) for value in cotangents.values()):
        raise ValueError('One cotangent per seed is required for every component')
    for name, value in cotangents.items():
        require_finite(value, f'{name} replay cotangent')
    cpu_rng = torch.get_rng_state()
    cuda_rng = torch.cuda.get_rng_state_all() if any(parameter.is_cuda for parameter in parameters) else None

    def attempt(scale):
        if trace is not None:
            trace.release()
            trace.reset()
        totals = {name: [torch.zeros_like(parameter, device='cpu', dtype=torch.float64)
                         for parameter in parameters] for name in cotangents}
        features = []
        for index, seed in enumerate(seeds):
            if trace is not None:
                trace.sample(seed)
            feature = sample_features(seed)
            require_finite(feature, 'replayed features')
            features.append(feature.detach().cpu())
            for component_index, (name, cotangent) in enumerate(cotangents.items()):
                vjp = (feature * cotangent[index:index + 1].to(feature)).sum()
                require_finite(vjp, f'unscaled {name} VJP')
                scaled = vjp * scale
                if not torch.isfinite(scaled):
                    raise ScaleOverflow(f'{name} scaled VJP overflow')
                if trace is not None:
                    trace.begin(name, scale)
                try:
                    leaves = trace.leaves if trace is not None else []
                    gradients = torch.autograd.grad(
                        scaled, parameters + leaves, retain_graph=component_index + 1 < len(cotangents), allow_unused=True,
                    )[:len(parameters)]
                finally:
                    if trace is not None:
                        trace.end()
                if all(gradient is None for gradient in gradients):
                    raise RuntimeError(f'{name} replay has no connection to the LoRA parameters')
                for total, gradient in zip(totals[name], gradients):
                    if gradient is not None:
                        if not torch.isfinite(gradient).all():
                            raise ScaleOverflow(f'{name} scaled parameter gradient overflow')
                        total.add_(gradient.detach().cpu().double() / scale)
                del gradients, vjp, scaled
            del feature
            if trace is not None:
                trace.release()
        for name, values in totals.items():
            for value in values:
                require_finite(value, f'{name} accumulated unscaled parameter gradient')
        return totals, torch.cat(features)

    retries, scale = [], float(initial_scale)
    for index in range(max_retries + 1):
        torch.set_rng_state(cpu_rng)
        if cuda_rng is not None:
            torch.cuda.set_rng_state_all(cuda_rng)
        try:
            gradients, features = attempt(scale)
            metadata = dict(loss_scale=scale, retries=retries)
            if trace is not None:
                metadata['stage_gradients'] = trace.records
            return gradients, features, metadata
        except ScaleOverflow as error:
            if trace is not None:
                trace.release()
            retries.append(dict(attempt=index + 1, loss_scale=scale, reason=str(error)))
            if index == max_retries:
                raise FloatingPointError(
                    f'Diagnostic parameter VJP remained non-finite after {index + 1} attempts; '
                    f'last scale {scale}. Inspect precision/gradient magnitude before further training.'
                ) from error
            scale *= .5
        except Exception:
            if trace is not None:
                trace.release()
            raise


class GradientTrace:
    """Record tensor/adjoint norms without retaining completed replay graphs.

    A single replay can differentiate multiple loss components. Hooks divide by
    that component's explicit AMP scale, so stage norms describe unscaled VJPs.
    Failed AMP attempts are discarded by ``reset`` just like parameter VJPs.
    """
    def __init__(self):
        self.reset()

    def reset(self):
        self.records, self.active, self.handles, self.leaves = [], None, [], []

    def sample(self, seed):
        self.seed = seed

    def record(self, name, tensor):
        value = tensor.detach()
        finite = bool(torch.isfinite(value).all())
        row = dict(seed=self.seed, stage=name, shape=list(value.shape), dtype=str(value.dtype),
                   requires_grad=tensor.requires_grad, finite=finite,
                   value_l2=float(value.double().norm()) if finite else None, gradients={})
        self.records.append(row)
        if tensor.requires_grad:
            if tensor.is_leaf and not any(tensor is item for item in self.leaves):
                # autograd.grad(parameters) can prune the detached prefix leaf.
                # Explicitly request it so its adjoint is actually measured.
                self.leaves.append(tensor)
            def observe(gradient):
                if self.active is not None:
                    component, scale = self.active
                    finite = bool(torch.isfinite(gradient).all())
                    row['gradients'][component] = dict(finite=finite,
                        l2=float(gradient.detach().double().norm() / scale) if finite else None,
                        max_abs=float(gradient.detach().double().abs().max() / scale) if finite else None)
                return gradient
            self.handles.append(tensor.register_hook(observe))

    def begin(self, component, scale):
        self.active = component, scale

    def end(self):
        self.active = None

    def release(self):
        for handle in self.handles:
            handle.remove()
        self.handles.clear()
        self.leaves.clear()


def vector_statistics(values):
    values = [value.detach().cpu().double() for value in values]
    return dict(l2=math.sqrt(sum(float(v.square().sum()) for v in values)),
                max_abs=max((float(v.abs().max()) for v in values), default=0.0))


def gradient_alignment(components):
    """Pairwise gradient geometry. ``negative_reward`` is a minimization loss."""
    names = list(components)
    norms = {name: vector_statistics(components[name])['l2'] for name in names}
    cosines = {}
    for i, left in enumerate(names):
        for right in names[i + 1:]:
            dot = sum(float((a.detach().cpu().double() * b.detach().cpu().double()).sum())
                      for a, b in zip(components[left], components[right]))
            denominator = norms[left] * norms[right]
            cosines[f'{left}__{right}'] = max(-1.0, min(1.0, dot / denominator)) if denominator else None
    return dict(norms=norms, cosines=cosines,
                sign='Positive cosine with negative_reward means an infinitesimal negative-gradient step would increase reward under the configured derivative.')


def module_gradient_statistics(names, gradients):
    grouped = {}
    for index, name in enumerate(names):
        module = name.split('.lora_')[0]
        entry = grouped.setdefault(module, {component: [] for component in gradients})
        for component, values in gradients.items():
            entry[component].append(values[index])
    return {name: gradient_alignment(components) for name, components in grouped.items()}


def parameter_update_statistics(before, parameters, gradients=None):
    """Measure the applied optimizer displacement, not a learning-rate proxy."""
    delta = [p.detach().cpu().double() - old.detach().cpu().double() for p, old in zip(parameters, before)]
    result = vector_statistics(delta)
    old_norm = vector_statistics(before)['l2']
    result['relative_l2'] = result['l2'] / old_norm if old_norm else None
    if gradients:
        result['first_order_loss_changes'] = {
            name: sum(float((change * value.detach().cpu().double()).sum()) for change, value in zip(delta, values))
            for name, values in gradients.items()}
        result['interpretation'] = 'Gradient dot actual parameter displacement; local prediction only, using the configured truncated derivative.'
    return result


def finite_difference_check(parameters, direction, loss_function, analytic, epsilons):
    """Central differences for a closure whose detached prefix is already fixed.

    The caller MUST capture the unperturbed cutoff latent outside this function.
    Re-running that prefix at +/- epsilon would test a different derivative.
    Restores exact parameters and RNGs even when the closure raises an error.
    Repeated base values and actual stored parameter displacements are evidence
    for interpretation, not automatic pass/fail thresholds.
    """
    parameters = list(parameters)
    if (not parameters or len(parameters) != len(direction) or len(parameters) != len(analytic)
            or not epsilons or any(not math.isfinite(e) or e <= 0 for e in epsilons)):
        raise ValueError('Expected a direction and analytic gradient per parameter and positive finite epsilon values')
    originals = [p.detach().clone() for p in parameters]
    for parameter, vector, gradient in zip(parameters, direction, analytic):
        if parameter.shape != vector.shape or parameter.shape != gradient.shape:
            raise ValueError('Finite-difference parameter, direction and gradient shapes must agree')
        require_finite(parameter, 'finite-difference parameters')
        require_finite(vector, 'finite-difference direction')
        require_finite(gradient, 'finite-difference analytic gradient')
    cpu_rng = torch.get_rng_state()
    cuda_rng = torch.cuda.get_rng_state_all() if any(p.is_cuda for p in parameters) else None
    direction = [d.detach().to(p) for p, d in zip(parameters, direction)]
    for vector in direction:
        require_finite(vector, 'cast finite-difference direction')
    norm = vector_statistics(direction)['l2']
    if not norm:
        raise ValueError('Finite-difference direction must be nonzero')
    direction = [d / norm for d in direction]
    expected = sum(float((g.detach().cpu().double() * d.detach().cpu().double()).sum())
                   for g, d in zip(analytic, direction))

    def evaluate(sign, epsilon):
        torch.set_rng_state(cpu_rng)
        if cuda_rng is not None:
            torch.cuda.set_rng_state_all(cuda_rng)
        with torch.no_grad():
            squared_norm, squared_error, projection = 0., 0., 0.
            changed, total = 0, 0
            for parameter, original, vector in zip(parameters, originals, direction):
                parameter.copy_(original + sign * epsilon * vector)
                delta = parameter.detach().cpu().double() - original.detach().cpu().double()
                ideal_direction = vector.detach().cpu().double()
                squared_norm += float(delta.square().sum())
                squared_error += float((delta - sign * epsilon * ideal_direction).square().sum())
                projection += float((delta * ideal_direction).sum())
                changed += int(torch.count_nonzero(delta))
                total += delta.numel()
            value = loss_function()
            if value.ndim != 0:
                raise ValueError('Finite-difference loss must be scalar')
            require_finite(value, 'fixed-prefix finite difference loss')
            displacement = dict(l2=math.sqrt(squared_norm), signed_direction_projection=projection,
                intended_l2=epsilon, absolute_displacement_error=math.sqrt(squared_error),
                relative_displacement_error=math.sqrt(squared_error) / epsilon if epsilon else None,
                changed_parameter_fraction=changed / total if total else 0.)
            return float(value.detach()), displacement
    rows = []
    try:
        base, _ = evaluate(0, 0.)
        repeated_base, _ = evaluate(0, 0.)
        repeat_span = abs(repeated_base - base)
        for epsilon in epsilons:
            (plus, plus_displacement), (minus, minus_displacement) = evaluate(1, epsilon), evaluate(-1, epsilon)
            observed = (plus - minus) / (2 * epsilon)
            signal = abs(plus - minus)
            rows.append(dict(epsilon=epsilon, plus_loss=plus, minus_loss=minus,
                analytic_directional_derivative=expected, central_difference=observed,
                absolute_error=abs(observed - expected),
                relative_error=abs(observed - expected) / max(abs(observed), abs(expected), 1e-12),
                plus_displacement=plus_displacement, minus_displacement=minus_displacement,
                central_loss_signal_abs=signal,
                signal_to_repeat_span=signal / repeat_span if repeat_span else None))
    finally:
        with torch.no_grad():
            for parameter, original in zip(parameters, originals):
                parameter.copy_(original)
        torch.set_rng_state(cpu_rng)
        if cuda_rng is not None:
            torch.cuda.set_rng_state_all(cuda_rng)
    return dict(prefix_policy='Unperturbed detached prefix held fixed for both finite-difference perturbations.',
                direction='Unit L2 parameter-space direction', records=rows,
                unperturbed_loss=base, repeated_unperturbed_loss=repeated_base,
                repeated_loss_abs_difference=repeat_span,
                repeat_interpretation='Two unperturbed forwards with identical RNG states. Agreement does not bound rounding errors in perturbed forwards; null signal_to_repeat_span means the observed repeat span was zero.',
                caveat='Finite precision, activation kinks and finite epsilon can affect agreement; compare an epsilon sweep, preferably in fp32.')


def feature_loss_checks(current, loss_function, cotangents, epsilons):
    """Check each loss derivative at fixed features, without the generator.

    Keep the feature dtype and fixed reference/target tensors used by training.
    This isolates scalar-objective derivatives from the sampler/encoder VJP.
    Each nonzero component uses its own unit feature-gradient direction.
    """
    require_finite(current, 'feature-loss check input')
    features = current.detach().clone()
    with torch.no_grad():
        values = loss_function(features)
    results = {}
    for name, gradient in cotangents.items():
        if name not in values or gradient.shape != features.shape:
            raise ValueError('Feature-loss cotangents must name scalar losses and match the feature shape')
        if values[name].ndim != 0:
            raise ValueError('Feature-loss check requires scalar losses')
        require_finite(values[name], f'{name} feature-loss value')
        require_finite(gradient, f'{name} feature-loss cotangent')
        if not vector_statistics([gradient])['l2']:
            results[name] = dict(status='skipped_zero_gradient', unperturbed_loss=float(values[name].detach()))
            continue
        def objective(name=name):
            return loss_function(features)[name]
        result = finite_difference_check([features], [gradient], objective, [gradient], epsilons)
        result.update(status='measured', direction='Unit L2 feature-space direction',
                      prefix_policy='Generator is not evaluated; all feature-loss reference inputs stay fixed.')
        results[name] = result
    return dict(feature_shape=list(features.shape), feature_dtype=str(features.dtype), components=results,
                interpretation='Loss derivatives with respect to features only. Agreement does not establish generator or encoder backward correctness.')


def gradient_statistics(transport, preservation, weight):
    transport = [value.detach().cpu().double() for value in transport]
    preservation = [value.detach().cpu().double() for value in preservation]
    nt = math.sqrt(sum(float(value.square().sum()) for value in transport))
    nr = math.sqrt(sum(float(value.square().sum()) for value in preservation))
    dot = sum(float((left * right).sum()) for left, right in zip(transport, preservation))
    total = math.sqrt(sum(float((left + weight * right).square().sum())
                          for left, right in zip(transport, preservation)))
    return dict(transport_norm=nt, raw_preservation_norm=nr, weighted_preservation_norm=weight * nr,
                weighted_preservation_to_transport_ratio=weight * nr / nt if nt else None,
                transport_preservation_cosine=max(-1.0, min(1.0, dot / (nt * nr))) if nt and nr else None,
                combined_norm_from_component_sum=total,
                cosine_note='Undefined (null) when either component gradient is zero.')


def compare_parameter_gradients(reference, actual):
    """Expose magnitudes and angles as well as the numerical warning label."""
    result = {}
    for name in reference:
        left = torch.cat([value.detach().cpu().double().flatten() for value in reference[name]])
        right = torch.cat([value.detach().cpu().double().flatten() for value in actual[name]])
        denominator = float(left.norm() * right.norm())
        result[name] = dict(**compare_features(left, right),
            reference_l2=float(left.norm()), compared_l2=float(right.norm()),
            cosine=max(-1., min(1., float(left @ right) / denominator)) if denominator else None)
    return result


def fixed_cotangent_checks(parameters, sample_features, base_features, cotangents, parameter_grads, epsilons):
    """Test the generator/encoder derivative without differentiating the loss.

    sample_features must capture fixed detached prefixes. Each cotangent remains
    constant throughout its sweep, and each component uses its own parameter
    gradient direction. Double reduction reduces scalar cancellation only; it
    does not change the precision of the sampled features or model computation.
    """
    results = {}
    base = base_features.detach().double()
    for name, cotangent in cotangents.items():
        gradient = parameter_grads[name]
        if not vector_statistics(gradient)['l2']:
            results[name] = dict(status='skipped_zero_parameter_gradient')
            continue
        fixed = cotangent.detach().to(base)
        def objective():
            value = sample_features().to(base)
            if value.shape != base.shape or fixed.shape != base.shape:
                raise ValueError('Fixed-cotangent feature shapes differ')
            return ((value - base) * fixed).sum()
        result = finite_difference_check(parameters, gradient, objective, gradient, epsilons)
        result.update(status='measured', scalar='sum((features(theta) - base_features) * fixed_cotangent)',
                      scalar_reduction_dtype='float64', component=name)
        results[name] = result
    return dict(components=results,
        interpretation='Checks sampler/VAE/encoder VJPs with fixed loss cotangents and fixed detached prefixes; excludes changes in the loss gradient itself. No optimizer is used.')


def numerical_comparisons(record):
    """Collect replay checks for status reporting, excluding measured FD sweeps."""
    results = {name: record[name] for name in ('replay_features', 'frozen_prefix_features') if name in record}
    if record.get('phase') == 'zero_lora' and 'adapter_vs_original_features' in record:
        results['zero_lora_features'] = record['adapter_vs_original_features']
    groups = {name: record[name] for name in ('checkpointing_comparison', 'repeated_vjp_comparison') if name in record}
    groups.update({f'trace_checkpointing_{name}': value for name, value in record.get('trace_comparisons', {}).items()})
    for name, group in groups.items():
        if 'features' in group:
            results[f'{name}/features'] = group['features']
        results.update({f'{name}/{component}': value for component, value in group.get('gradients', {}).items()})
    return results


def local_metric_report(square_root, relative_threshold=1e-6, anchor_count=None):
    root = square_root.detach().cpu().double()
    require_finite(root, 'local metric square root')
    eigenvalues = torch.linalg.eigvalsh(root @ root.T).flip(0).clamp_min(0)
    largest = float(eigenvalues[0])
    rank = int((eigenvalues > largest * relative_threshold).sum()) if largest else 0
    return dict(eigenvalues=eigenvalues.tolist(), numerical_rank=rank,
                relative_eigenvalue_threshold=relative_threshold,
                directions_below_threshold=root.shape[0] - rank,
                anchor_count=anchor_count,
                exact_rank_upper_bound=min(root.shape[0], anchor_count) if anchor_count is not None else None,
                interpretation='A local metric formed from anchor gradient outer products has rank at most its number of anchors. '
                               'Directions inside U can be unpenalized by the local transport cost; '
                               'numerical rank depends on the threshold and float32 saved root. This does not prove the global subspace is poor.')


def file_hash(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def verify_probe_integrity(root, checkpoint, cfg):
    from .integrity import verify_geometry_receipt, verify_receipt
    geometry_verified = verify_geometry_receipt(root, cfg)
    checkpoint_verified = verify_receipt(checkpoint, 'checkpoint-integrity.json', required=(
        'pytorch_lora_weights.safetensors', 'training-state.pt', 'config.json'))
    return dict(geometry_receipt_verified=geometry_verified, checkpoint_receipt_verified=checkpoint_verified,
                legacy_unverified=not (geometry_verified and checkpoint_verified),
                interpretation='Available receipts are verified against all recorded files. A false flag means the historical receipt is absent, not that its original bytes have been verified; the checkpoint-state geometry hash and protocol are checked separately.')


def run(args):
    from .numerics import strict_numerics, source_strict_numerics
    enabled = getattr(args, 'strict_numerics', False) or source_strict_numerics(getattr(args, 'output', None))
    with strict_numerics(enabled=enabled) as policy:
        return _run(args, policy)


def _run(args, numerical_policy):
    # Set these before importing model libraries; every model revision is pinned.
    os.environ['HF_HUB_OFFLINE'] = '1'
    os.environ['HF_DATASETS_OFFLINE'] = '1'
    os.environ['TRANSFORMERS_OFFLINE'] = '1'
    from peft import get_peft_model_state_dict, set_peft_model_state_dict
    from .config import Config, fingerprint, protocol, read_prompts
    from .models import PickScoreFeatures, StudentSampler, require_cuda
    from .prepare import load, sample_seed
    from .transport import Transport, preservation
    from .diagnostic_metrics import metric_reward_calibration
    from .numerics import numerics_settings

    if getattr(args, 'isolate_gradients', False) and not getattr(args, 'finite_difference_eps', None):
        raise ValueError('--isolate-gradients requires --finite-difference-eps')
    phases = tuple(getattr(args, 'phases', ('zero_lora', 'checkpoint')))
    if phases not in (('zero_lora',), ('checkpoint',), ('zero_lora', 'checkpoint')):
        raise ValueError('--phases must be zero_lora, checkpoint, or zero_lora checkpoint in that order')

    root = args.output.resolve()
    checkpoint = args.checkpoint.resolve() if args.checkpoint else Path((root / 'latest-checkpoint.txt').read_text().strip()).resolve()
    if not checkpoint.is_dir():
        raise ValueError(f'Checkpoint directory does not exist: {checkpoint}')
    config_path = root / 'train-config.json'
    if not config_path.exists():
        config_path = root / 'resolved-config.json'
    cfg = Config.load(config_path)
    integrity = verify_probe_integrity(root, checkpoint, cfg)
    for name in ('student_revision', 'pickscore_revision', 'processor_revision'):
        if not re.fullmatch(r'[0-9a-f]{40}', getattr(cfg, name)):
            raise ValueError(f'{name} must be a pinned commit for an offline reproducible probe')
    prompts = read_prompts(root / 'train-prompts.jsonl')
    if not 1 <= args.prompts <= len(prompts):
        raise ValueError(f'--prompts must be between 1 and {len(prompts)} training prompts')
    bank = load(root / 'geometry.pt')
    if cfg.teacher_source != 'cached_comparisons':
        raise ValueError('This probe expects cached comparison geometry')
    if bank['protocol_hash'] != fingerprint(protocol(cfg, prompts)):
        raise ValueError('Saved geometry does not match the training protocol')
    geometry_hash = file_hash(root / 'geometry.pt')
    state_path = checkpoint / 'training-state.pt'
    if not state_path.exists():
        raise ValueError('Probe requires training-state.pt to verify geometry and restore the exact float32 training adapter')
    state = load(state_path)
    if state['geometry_hash'] != geometry_hash:
        raise ValueError('Checkpoint was trained against a different geometry file')
    ignored = {'updates', 'checkpoint_every'}
    saved_config = Config(**state['config']).to_dict()  # Fill backward-compatible defaults for older checkpoints.
    if any(saved_config.get(key) != value for key, value in cfg.to_dict().items() if key not in ignored):
        raise ValueError('Checkpoint configuration differs from this training run')
    checkpoint_adapter, checkpoint_step = state['adapter'], state['step']
    del state
    source_cfg = cfg
    cfg = replace(cfg, precision=getattr(args, 'precision', None) or cfg.precision,
                  activation_checkpointing=(cfg.activation_checkpointing if getattr(args, 'checkpointing', None) is None else args.checkpointing == 'on'))
    require_cuda(cfg)
    destination = args.destination.resolve() if args.destination else root / 'diagnostics' / f'probe-{checkpoint.name}'
    destination.mkdir(parents=True, exist_ok=False)
    report_path = destination / 'report.json'
    started = time.monotonic()
    report = dict(schema_version=2, status='running', run=str(root), checkpoint=str(checkpoint), checkpoint_step=checkpoint_step,
                  geometry_sha256=geometry_hash, checkpoint_state_sha256=file_hash(state_path),
                  diagnostic_code_sha256={name: file_hash(Path(__file__).with_name(name)) for name in
                                          ('probe.py', 'models.py', 'numerics.py', 'transport.py')},
                  source_configuration=source_cfg.to_dict(), configuration=cfg.to_dict(), integrity=integrity, thresholds=THRESHOLDS,
                  records=[], optimizer_updates=0,
                  derivative_validation='manual_review_required' if getattr(args, 'finite_difference_eps', None) else 'not_measured',
                  comparison_rule='Warning/severe requires BOTH the absolute and relative L2 thresholds to be exceeded.',
                  threshold_interpretation='These are engineering tolerances for this probe, not mathematical proof of exact gradient equivalence.',
                  limitations=[
                      'These are fixed training prompts, not held-out quality evidence.',
                      'Both phases use identical configured student noises and teacher-image indices. Precision overrides use the same float32 source noise before native-dtype casting.',
                      'Parameter VJPs follow the configured truncated denoising cutoff; this is not a full-denoising-gradient claim.',
                      'Component VJPs are unscaled separately and summed in CPU float64 for robust norms; rounding can differ slightly from float32 training accumulation.',
                      'Cross-precision comparisons should use the checkpoint phase, which restores identical float32 adapter values; fresh LoRA A initialization can round differently across native model precisions.',
                      'No optimizer is constructed; existing logs, geometry, configuration, and checkpoint files are never rewritten.',
                      'Completion and checkpoint/replay tolerance labels are not finite-difference approval; interpret the full epsilon sweep and repeated-forward variation.',
                  ])

    def save():
        report_path.write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')

    save()
    try:
        torch.manual_seed(cfg.seed)
        torch.cuda.manual_seed_all(cfg.seed)
        fixed_rng = torch.Generator().manual_seed(cfg.seed)
        prompt_ids = torch.randperm(len(prompts), generator=fixed_rng)[:args.prompts].tolist()
        report['prompt_ids'] = prompt_ids
        report['numerics'] = dict(torch=torch.__version__, cuda=torch.version.cuda,
            gpu=torch.cuda.get_device_name(0), sampling_precision=cfg.precision,
            pickscore_dtype='float32', lora_master_dtype='float32', parameter_norm_reduction='float64 CPU',
            gradient_steps=cfg.gradient_steps, student_steps=cfg.student_steps,
            activation_checkpointing=cfg.activation_checkpointing,
            strict_numerics_requested=numerical_policy['enabled'],
            strict_numerics_policy=numerical_policy,
            **numerics_settings(),
            packages={name: importlib.metadata.version(name) for name in ('diffusers', 'transformers', 'peft')})
        student = StudentSampler(cfg, trainable=True)
        model, transport = PickScoreFeatures(cfg), Transport(cfg.epsilon)
        parameters = student.parameters()
        if any(parameter.dtype != torch.float32 for parameter in parameters):
            raise ValueError('Probe expects the same float32 LoRA master parameters used during training')
        geometry = {key: bank[key].to('cuda') for key in ('U', 'root')}
        initial_adapter = get_peft_model_state_dict(student.pipe.unet)
        if set(initial_adapter) != set(checkpoint_adapter):
            raise ValueError('Checkpoint adapter keys differ from the fresh training adapter')
        for name, value in checkpoint_adapter.items():
            if value.dtype != torch.float32 or value.shape != initial_adapter[name].shape:
                raise ValueError(f'Checkpoint adapter shape/dtype differs from training: {name}')
            require_finite(value, f'checkpoint adapter {name}')

        for phase in phases:
            if phase == 'checkpoint':
                set_peft_model_state_dict(student.pipe.unet, checkpoint_adapter, adapter_name='default')
                actual = get_peft_model_state_dict(student.pipe.unet)
                if any(not torch.equal(actual[name].detach().cpu(), value) for name, value in checkpoint_adapter.items()):
                    raise ValueError('Checkpoint adapter did not restore exactly into float32 parameters')
            before = {name: value.detach().cpu().clone() for name, value in get_peft_model_state_dict(student.pipe.unet).items()}
            for prompt_id in prompt_ids:
                record = dict(phase=phase, prompt_id=prompt_id, prompt=prompts[prompt_id])
                report['records'].append(record)
                seeds = [sample_seed(cfg.seed, 'fixed-gradient-probe-v1', prompt_id, index) for index in range(cfg.student_batch)]
                selection_rng = torch.Generator().manual_seed(sample_seed(cfg.seed, 'fixed-probe-teachers', prompt_id, 0))
                selection = torch.randperm(bank['teacher_features'].shape[1], generator=selection_rng)[:cfg.teacher_batch]
                record.update(student_seeds=seeds, teacher_indices=selection.tolist(),
                              local_metric=local_metric_report(bank['root'][prompt_id], anchor_count=bank['gradients'].shape[1]))
                conditioning = student.conditioning(prompts[prompt_id])
                current, reference = [], []
                with torch.no_grad():
                    for seed in seeds:
                        noise = student.noise(seed)
                        with student.original():
                            reference.append(model.encode_images(student.sample(noise, conditioning)))
                        current.append(model.encode_images(student.sample(noise, conditioning)))
                current, reference = torch.cat(current), torch.cat(reference)
                record['adapter_vs_original_features'] = compare_features(reference, current)
                if phase == 'zero_lora' and record['adapter_vs_original_features']['status'] == 'severe':
                    raise ValueError('Fresh zero-LoRA features severely differ from the disabled adapter; inspect initialization and precision before training')
                target = bank['teacher_features'][prompt_id, selection].to('cuda')
                ids = torch.tensor([prompt_id], device='cuda')

                with torch.no_grad():
                    text = model.encode_text([prompts[prompt_id]])
                    comparison_features = torch.cat([target, reference, current])
                    record['local_metric_reward_check'] = metric_reward_calibration(
                        comparison_features, model.score(comparison_features, text),
                        geometry['U'], geometry['root'][prompt_id], labels=(
                            [f'teacher-{j}' for j in range(len(target))] +
                            [f'original-{j}' for j in range(len(reference))] +
                            [f'current-{j}' for j in range(len(current))]))
                    del comparison_features

                def losses(value):
                    return dict(transport=transport(value[None], target[None], geometry, ids),
                                preservation=preservation(value, reference, geometry['U']),
                                negative_reward=-model.score(value, text).mean())

                values, gradients = component_feature_gradients(current, losses)
                record['first_pass_losses'] = dict(**values, weighted_preservation=cfg.preservation_weight * values['preservation'],
                                                  total=values['transport'] + cfg.preservation_weight * values['preservation'])
                record['feature_gradients'] = gradient_statistics([gradients['transport']], [gradients['preservation']], cfg.preservation_weight)
                with torch.no_grad():
                    gain = (model.score(current, text) - model.score(reference, text)).mean()
                    require_finite(gain, 'PickScore gain')
                    record['pickscore_gain'] = float(gain)

                trace = GradientTrace() if getattr(args, 'trace_gradients', False) else None

                def replay(seed):
                    return model.encode_images(student.sample(student.noise(seed), conditioning, cfg.gradient_steps, trace=trace), trace=trace)

                parameter_grads, replayed, scaling = replay_parameter_gradients(
                    replay, seeds, gradients, parameters,
                    initial_scale=1024.0 if cfg.precision == 'fp16' else 1.0,
                    max_retries=10 if cfg.precision == 'fp16' else 0, trace=trace,
                )
                record['replay_features'] = compare_features(current, replayed)
                record['parameter_gradients'] = gradient_statistics(parameter_grads['transport'], parameter_grads['preservation'], cfg.preservation_weight)
                record['vjp_scaling'] = scaling
                names = [name for name, parameter in student.pipe.unet.named_parameters() if parameter.requires_grad]
                combined = [a + cfg.preservation_weight * b for a, b in zip(parameter_grads['transport'], parameter_grads['preservation'])]
                record['gradient_alignment'] = gradient_alignment({**parameter_grads, 'combined': combined})
                record['lora_modules'] = module_gradient_statistics(names, parameter_grads)
                if getattr(args, 'compare_checkpointing', False):
                    other = not cfg.activation_checkpointing
                    other_trace = GradientTrace() if trace is not None else None
                    def alternate(seed):
                        return model.encode_images(student.sample(student.noise(seed), conditioning, cfg.gradient_steps,
                            checkpointing=other, trace=other_trace), checkpointing=other, trace=other_trace)
                    other_grads, other_features, other_scaling = replay_parameter_gradients(
                        alternate, seeds, gradients, parameters,
                        initial_scale=1024.0 if cfg.precision == 'fp16' else 1.0,
                        max_retries=10 if cfg.precision == 'fp16' else 0, trace=other_trace)
                    record['checkpointing_comparison'] = dict(reference=cfg.activation_checkpointing, compared=other,
                        tracing_enabled_on_both=trace is not None,
                        cotangents='Identical loss cotangents from the reference first pass',
                        features=compare_features(replayed, other_features),
                        gradients=compare_parameter_gradients(parameter_grads, other_grads),
                        vjp_scaling=other_scaling)
                    del other_grads, other_features
                if getattr(args, 'isolate_gradients', False):
                    record['feature_loss_checks'] = feature_loss_checks(current, losses, gradients,
                        getattr(args, 'feature_difference_eps', None) or [.1, .03, .01])
                    repeated_grads, repeated_features, repeated_scaling = replay_parameter_gradients(
                        replay, seeds, gradients, parameters,
                        initial_scale=1024.0 if cfg.precision == 'fp16' else 1.0,
                        max_retries=10 if cfg.precision == 'fp16' else 0, trace=trace)
                    record['repeated_vjp_comparison'] = dict(features=compare_features(replayed, repeated_features),
                        gradients=compare_parameter_gradients(parameter_grads, repeated_grads),
                        vjp_scaling=repeated_scaling)
                    del repeated_grads, repeated_features
                    if trace is not None:
                        record['trace_comparisons'] = {}
                        for checkpointing in ([cfg.activation_checkpointing, not cfg.activation_checkpointing]
                                              if getattr(args, 'compare_checkpointing', False) else [cfg.activation_checkpointing]):
                            # A separate trace-on/off comparison at a fixed checkpointing setting.
                            # For the alternate setting, compare against a fresh traced replay.
                            tracing_reference = parameter_grads
                            tracing_features = replayed
                            if checkpointing != cfg.activation_checkpointing:
                                tracing_reference, tracing_features, _ = replay_parameter_gradients(alternate, seeds, gradients, parameters,
                                    initial_scale=1024.0 if cfg.precision == 'fp16' else 1.0,
                                    max_retries=10 if cfg.precision == 'fp16' else 0, trace=other_trace)
                            def untraced(seed):
                                return model.encode_images(student.sample(student.noise(seed), conditioning, cfg.gradient_steps,
                                    checkpointing=checkpointing), checkpointing=checkpointing)
                            untraced_grads, untraced_features, _ = replay_parameter_gradients(untraced, seeds, gradients, parameters,
                                initial_scale=1024.0 if cfg.precision == 'fp16' else 1.0,
                                max_retries=10 if cfg.precision == 'fp16' else 0)
                            record['trace_comparisons'][str(checkpointing)] = dict(checkpointing=checkpointing,
                                features=compare_features(tracing_features, untraced_features),
                                gradients=compare_parameter_gradients(tracing_reference, untraced_grads))
                            del untraced_grads, untraced_features, tracing_reference, tracing_features
                    save()
                if getattr(args, 'finite_difference_eps', None):
                    # Compute this ONCE at the unperturbed adapter; the closure
                    # must never recompute the parameter-dependent prefix.
                    prefixes = {seed: student.freeze_prefix(student.noise(seed), conditioning, cfg.gradient_steps)
                                for seed in seeds}
                    def frozen_features():
                        # Preserve the analytic forward's grad-enabled execution path,
                        # including checkpointing, then discard each sample graph.
                        features = []
                        for seed in seeds:
                            feature_trace = GradientTrace() if trace is not None else None
                            if feature_trace is not None:
                                feature_trace.sample(seed)
                            try:
                                with torch.enable_grad():
                                    value = model.encode_images(student.sample(student.noise(seed), conditioning,
                                        cfg.gradient_steps, prefix=prefixes[seed], trace=feature_trace), trace=feature_trace)
                                features.append(value.detach())
                                del value
                            finally:
                                if feature_trace is not None:
                                    feature_trace.release()
                        return torch.cat(features)
                    fixed_base = frozen_features()
                    record['frozen_prefix_features'] = compare_features(current, fixed_base)
                    with torch.no_grad():
                        record['frozen_prefix_losses'] = {name: float(value) for name, value in losses(fixed_base).items()}
                    if getattr(args, 'isolate_gradients', False):
                        feature_path = destination / f'features-{phase}-prompt-{prompt_id}.pt'
                        torch.save(dict(current=current.cpu(), frozen_prefix_features=fixed_base.cpu(), reference=reference.cpu(),
                            target=target.cpu(), U=geometry['U'].cpu(), root=geometry['root'][prompt_id].cpu(),
                            cotangents={name: value.cpu() for name, value in gradients.items()},
                            text=text.cpu(), epsilon=cfg.epsilon, preservation_weight=cfg.preservation_weight,
                            prompt_id=prompt_id, phase=phase, seeds=seeds), feature_path)
                        record['feature_snapshot'] = dict(file=feature_path.name, sha256=file_hash(feature_path),
                            contents='Fixed feature tensors, geometry and cotangents only; no model weights or generated pixels.')
                        save()
                        record['fixed_cotangent_checks'] = fixed_cotangent_checks(parameters, frozen_features,
                            fixed_base, gradients, parameter_grads, args.finite_difference_eps)
                        save()
                    def frozen_objective():
                        x = frozen_features()
                        values = losses(x)
                        return values['transport'] + cfg.preservation_weight * values['preservation']
                    if vector_statistics(combined)['l2']:
                        record['finite_difference'] = finite_difference_check(parameters, combined, frozen_objective,
                            combined, args.finite_difference_eps)
                    else:
                        record['finite_difference'] = dict(status='skipped_zero_objective_gradient')
                    del prefixes, fixed_base
                with torch.no_grad():
                    replay_losses = {}
                    for name, value in losses(replayed.to(current)).items():
                        require_finite(value, f'replayed {name} loss')
                        replay_losses[name] = float(value)
                record['replay_losses'] = dict(**replay_losses,
                    weighted_preservation=cfg.preservation_weight * replay_losses['preservation'],
                    total=replay_losses['transport'] + cfg.preservation_weight * replay_losses['preservation'])
                save()
                print(f'PROBE {phase} prompt={prompt_id} replay={record["replay_features"]["status"]}', flush=True)
                severe = [name for name, value in numerical_comparisons(record).items() if value['status'] == 'severe']
                if severe:
                    raise ValueError('Severe gradient/feature mismatch in: ' + ', '.join(severe))
                del parameter_grads, gradients, current, reference, target, replayed, combined
            after = get_peft_model_state_dict(student.pipe.unet)
            if any(not torch.equal(after[name].detach().cpu(), value) for name, value in before.items()):
                raise RuntimeError('Adapter parameters changed during a read-only probe')
            if any(parameter.grad is not None for parameter in parameters):
                raise RuntimeError('Probe unexpectedly populated parameter .grad fields')
        warnings = any(value['status'] == 'warning' for record in report['records']
                       for value in numerical_comparisons(record).values())
        report.update(status='complete_with_warnings' if warnings else 'complete',
                      seconds=time.monotonic() - started, adapter_parameters_unchanged=True)
        save()
        print(f'PROBE REPORT: {report_path}', flush=True)
        return not warnings
    except Exception as error:
        report.update(status='failed', error=f'{type(error).__name__}: {error}', seconds=time.monotonic() - started)
        save()
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True, help='Existing training run directory')
    parser.add_argument('--checkpoint', type=Path, help='Saved training checkpoint directory; defaults to latest')
    parser.add_argument('--prompts', type=int, default=4, help='Number of seeded training prompts (default: 4)')
    parser.add_argument('--destination', type=Path, help='New diagnostic directory; an existing directory is never overwritten')
    parser.add_argument('--trace-gradients', action='store_true', help='Record unscaled adjoint norms at each denoising/VAE/PickScore stage')
    parser.add_argument('--compare-checkpointing', action='store_true', help='Compare identical-input VJPs with checkpointing on/off')
    parser.add_argument('--precision', choices=('fp16', 'bf16', 'fp32'), help='Explicit numerical ablation; pinned source geometry remains fixed')
    parser.add_argument('--checkpointing', choices=('on', 'off'), help='Explicit activation-checkpointing override')
    parser.add_argument('--phases', choices=('zero_lora', 'checkpoint'), nargs='+', default=['zero_lora', 'checkpoint'],
                        help='Phases to inspect; checkpoint-only reduces the cost of a follow-up numerical check')
    parser.add_argument('--strict-numerics', action='store_true', help='Diagnostic reference: disable TF32, use math SDPA and request deterministic algorithms')
    parser.add_argument('--isolate-gradients', action='store_true', help='Separate feature-loss derivatives, fixed-cotangent model VJPs, repeatability and tracing; requires epsilon sweep')
    parser.add_argument('--feature-difference-eps', type=float, nargs='+', default=[.1, .03, .01], help='Feature-space epsilon sweep used by --isolate-gradients')
    parser.add_argument('--finite-difference-eps', type=float, nargs='+', help='Optional epsilon sweep with the detached denoising prefix held fixed; expensive')
    parser.add_argument('--strict-replay', action='store_true', help='Exit nonzero on numerical warnings after preserving the completed report')
    args = parser.parse_args()
    try:
        passed = run(args)
    except Exception as error:
        parser.exit(1, f'Probe failed: {error}\n')
    if args.strict_replay and not passed:
        parser.exit(1, 'Probe completed with numerical warnings; review the saved report before training.\n')


if __name__ == '__main__':
    main()
