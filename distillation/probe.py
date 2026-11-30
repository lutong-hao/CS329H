"""Read-only fixed-training-prompt checks of LoRA initialization and gradient replay."""
import argparse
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
                               *, initial_scale=1.0, max_retries=0):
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
        totals = {name: [torch.zeros_like(parameter, device='cpu', dtype=torch.float64)
                         for parameter in parameters] for name in cotangents}
        features = []
        for index, seed in enumerate(seeds):
            feature = sample_features(seed)
            require_finite(feature, 'replayed features')
            features.append(feature.detach().cpu())
            for component_index, (name, cotangent) in enumerate(cotangents.items()):
                vjp = (feature * cotangent[index:index + 1].to(feature)).sum()
                require_finite(vjp, f'unscaled {name} VJP')
                scaled = vjp * scale
                if not torch.isfinite(scaled):
                    raise ScaleOverflow(f'{name} scaled VJP overflow')
                gradients = torch.autograd.grad(
                    scaled, parameters, retain_graph=component_index + 1 < len(cotangents), allow_unused=True,
                )
                if all(gradient is None for gradient in gradients):
                    raise RuntimeError(f'{name} replay has no connection to the LoRA parameters')
                for total, gradient in zip(totals[name], gradients):
                    if gradient is not None:
                        if not torch.isfinite(gradient).all():
                            raise ScaleOverflow(f'{name} scaled parameter gradient overflow')
                        total.add_(gradient.detach().cpu().double() / scale)
                del gradients, vjp, scaled
            del feature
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
            return gradients, features, dict(loss_scale=scale, retries=retries)
        except ScaleOverflow as error:
            retries.append(dict(attempt=index + 1, loss_scale=scale, reason=str(error)))
            if index == max_retries:
                raise FloatingPointError(
                    f'Diagnostic parameter VJP remained non-finite after {index + 1} attempts; '
                    f'last scale {scale}. Inspect precision/gradient magnitude before further training.'
                ) from error
            scale *= .5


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


def local_metric_report(square_root, relative_threshold=1e-6):
    root = square_root.detach().cpu().double()
    require_finite(root, 'local metric square root')
    eigenvalues = torch.linalg.eigvalsh(root @ root.T).flip(0).clamp_min(0)
    largest = float(eigenvalues[0])
    rank = int((eigenvalues > largest * relative_threshold).sum()) if largest else 0
    return dict(eigenvalues=eigenvalues.tolist(), numerical_rank=rank,
                relative_eigenvalue_threshold=relative_threshold,
                directions_below_threshold=root.shape[0] - rank,
                interpretation='The rank is bounded by the number and span of the frozen anchor gradients. '
                               'Most directions inside U can be unpenalized by the local transport cost; '
                               'numerical rank depends on the threshold and float32 saved root. This does not prove the global subspace is poor.')


def file_hash(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def run(args):
    # Set these before importing model libraries; every model revision is pinned.
    os.environ['HF_HUB_OFFLINE'] = '1'
    os.environ['HF_DATASETS_OFFLINE'] = '1'
    os.environ['TRANSFORMERS_OFFLINE'] = '1'
    from peft import get_peft_model_state_dict, set_peft_model_state_dict
    from .config import Config, fingerprint, protocol, read_prompts
    from .models import PickScoreFeatures, StudentSampler, require_cuda
    from .prepare import load, sample_seed
    from .transport import Transport, preservation

    root = args.output.resolve()
    checkpoint = args.checkpoint.resolve() if args.checkpoint else Path((root / 'latest-checkpoint.txt').read_text().strip()).resolve()
    if not checkpoint.is_dir():
        raise ValueError(f'Checkpoint directory does not exist: {checkpoint}')
    config_path = root / 'train-config.json'
    if not config_path.exists():
        config_path = root / 'resolved-config.json'
    cfg = Config.load(config_path)
    require_cuda(cfg)
    for name in ('student_revision', 'pickscore_revision', 'processor_revision'):
        if not re.fullmatch(r'[0-9a-f]{40}', getattr(cfg, name)):
            raise ValueError(f'{name} must be a pinned commit for an offline reproducible probe')
    prompts = read_prompts(root / 'train-prompts.jsonl')
    if not 1 <= args.prompts <= len(prompts):
        raise ValueError(f'--prompts must be between 1 and {len(prompts)} training prompts')
    bank = load(root / 'geometry.pt')
    if cfg.teacher_source != 'cached_comparisons':
        raise ValueError('This probe supports cached comparison geometry with cached teacher targets')
    if bank['protocol_hash'] != fingerprint(protocol(cfg, prompts)):
        raise ValueError('Saved geometry does not match the training protocol')
    geometry_hash = file_hash(root / 'geometry.pt')
    state_path = checkpoint / 'training-state.pt'
    if not state_path.exists():
        raise ValueError('Probe requires training-state.pt to verify geometry and restore the exact float32 training adapter')
    state = load(state_path)
    if state['geometry_hash'] != geometry_hash:
        raise ValueError('Checkpoint was trained against a different geometry file')
    state['config'] = Config(**state['config']).to_dict()
    ignored = {'updates', 'checkpoint_every'}
    if any(state['config'].get(key) != value for key, value in cfg.to_dict().items() if key not in ignored):
        raise ValueError('Checkpoint configuration differs from this training run')
    checkpoint_adapter, checkpoint_step = state['adapter'], state['step']
    del state
    destination = args.destination.resolve() if args.destination else root / 'diagnostics' / f'probe-{checkpoint.name}'
    destination.mkdir(parents=True, exist_ok=False)
    report_path = destination / 'report.json'
    started = time.monotonic()
    report = dict(status='running', run=str(root), checkpoint=str(checkpoint), checkpoint_step=checkpoint_step,
                  geometry_sha256=geometry_hash, configuration=cfg.to_dict(), thresholds=THRESHOLDS,
                  records=[], optimizer_updates=0,
                  comparison_rule='Warning/severe requires BOTH the absolute and relative L2 thresholds to be exceeded.',
                  threshold_interpretation='These are engineering tolerances for this probe, not mathematical proof of exact gradient equivalence.',
                  limitations=[
                      'These are fixed training prompts, not held-out quality evidence.',
                      'Both phases use the same configured number of student noises and fixed teacher-image indices.',
                      'Parameter VJPs follow the configured truncated denoising cutoff; this is not a full-denoising-gradient claim.',
                      'Component VJPs are unscaled separately and summed in CPU float64 for robust norms; rounding can differ slightly from float32 training accumulation.',
                      'No optimizer is constructed; existing logs, geometry, configuration, and checkpoint files are never rewritten.',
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
            cudnn_deterministic=torch.backends.cudnn.deterministic,
            cuda_matmul_allow_tf32=torch.backends.cuda.matmul.allow_tf32,
            packages={name: importlib.metadata.version(name) for name in ('diffusers', 'transformers', 'peft')})
        student = StudentSampler(cfg, trainable=True)
        model, transport = PickScoreFeatures(cfg), Transport(cfg.epsilon, cfg.metric, cfg.local_metric_weight)
        parameters = student.parameters()
        if any(parameter.dtype != torch.float32 for parameter in parameters):
            raise ValueError('Probe expects the same float32 LoRA master parameters used during training')
        geometry = {key: bank[key].to('cuda') for key in ('U', 'root')}
        geometry["global_Hc"] = (bank["U"].double().T @ bank["H"].double() @ bank["U"].double()).float().to("cuda")
        initial_adapter = get_peft_model_state_dict(student.pipe.unet)
        if set(initial_adapter) != set(checkpoint_adapter):
            raise ValueError('Checkpoint adapter keys differ from the fresh training adapter')
        for name, value in checkpoint_adapter.items():
            if value.dtype != torch.float32 or value.shape != initial_adapter[name].shape:
                raise ValueError(f'Checkpoint adapter shape/dtype differs from training: {name}')
            require_finite(value, f'checkpoint adapter {name}')

        for phase in ('zero_lora', 'checkpoint'):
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
                              local_metric=local_metric_report(bank['root'][prompt_id]))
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

                text = model.encode_text([prompts[prompt_id]])
                def losses(value):
                    return dict(transport=transport(value[None], target[None], geometry, ids),
                                preservation=preservation(value, reference, geometry['U']),
                                reward=-model.score(value, text).mean())

                values, gradients = component_feature_gradients(current, losses)
                record['first_pass_losses'] = dict(**values, weighted_preservation=cfg.preservation_weight * values['preservation'],
                                                  total=values['transport'] + cfg.preservation_weight * values['preservation'])
                if getattr(args, 'numerics', False):
                    record['fixed_prefix_numerics'] = fixed_batch_numerics(student, model, seeds[0], conditioning, gradients['transport'][:1])
                record['feature_gradients'] = gradient_statistics([gradients['transport']], [gradients['preservation']], cfg.preservation_weight)
                with torch.no_grad():
                    text = model.encode_text([prompts[prompt_id]])
                    gain = (model.score(current, text) - model.score(reference, text)).mean()
                    require_finite(gain, 'PickScore gain')
                    record['pickscore_gain'] = float(gain)

                def replay(seed):
                    return model.encode_images(student.sample(student.noise(seed), conditioning, cfg.gradient_steps))

                parameter_grads, replayed, scaling = replay_parameter_gradients(
                    replay, seeds, gradients, parameters,
                    initial_scale=1024.0 if cfg.precision == 'fp16' else 1.0,
                    max_retries=10 if cfg.precision == 'fp16' else 0,
                )
                record['replay_features'] = compare_features(current, replayed)
                record['parameter_gradients'] = gradient_statistics(parameter_grads['transport'], parameter_grads['preservation'], cfg.preservation_weight)
                record['vjp_scaling'] = scaling
                from .diagnostics import module_gradient_norms
                record['module_gradients'] = {name: module_gradient_norms(
                    [n for n, p in student.pipe.unet.named_parameters() if p.requires_grad], values)
                    for name, values in parameter_grads.items()}
                record['reward_alignment'] = {name: gradient_statistics(values, parameter_grads['reward'], 1.0)['transport_preservation_cosine']
                    for name, values in parameter_grads.items() if name != 'reward'}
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
                if record['replay_features']['status'] == 'severe':
                    raise ValueError('Severe no-grad/replay feature mismatch for identical fixed weights/noise; inspect sampler determinism and precision before interpreting component gradients')
                del parameter_grads, gradients, current, reference, target, replayed
            after = get_peft_model_state_dict(student.pipe.unet)
            if any(not torch.equal(after[name].detach().cpu(), value) for name, value in before.items()):
                raise RuntimeError('Adapter parameters changed during a read-only probe')
            if any(parameter.grad is not None for parameter in parameters):
                raise RuntimeError('Probe unexpectedly populated parameter .grad fields')
        warnings = any(record['replay_features']['status'] == 'warning' or
                       (record['phase'] == 'zero_lora' and record['adapter_vs_original_features']['status'] == 'warning')
                       for record in report['records'])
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
    parser.add_argument('--numerics', action='store_true', help='Trace stage VJPs and compare checkpointing/finite differences with fixed prefix')
    parser.add_argument('--strict-replay', action='store_true', help='Exit nonzero on numerical warnings after preserving the completed report')
    args = parser.parse_args()
    try:
        passed = run(args)
    except Exception as error:
        parser.exit(1, f'Probe failed: {error}\n')
    if args.strict_replay and not passed:
        parser.exit(1, 'Probe completed with numerical warnings; review the saved report before training.\n')




def fixed_batch_numerics(student, model, seed, conditioning, cotangent, *, step_sizes=(1e-2, 1e-3)):
    """Real sampler VJP check with the detached prefix held fixed.

    Only one image graph is resident. The cotangent comes from the complete
    multi-image objective. This reports numerical errors rather than claiming
    that an fp16 finite difference proves correctness.
    """
    from .diagnostics import GradientTrace, module_gradient_norms
    parameters = student.parameters()
    names = [n for n, p in student.pipe.unet.named_parameters() if p.requires_grad]
    before = [p.detach().clone() for p in parameters]
    original_checkpointing = student.cfg.activation_checkpointing
    original_feature_checkpointing = model.use_checkpoint
    report, reference = {}, None
    try:
        # Compute exactly one unperturbed prefix, reused by all +/- perturbations.
        prefix_image, prefix = student.sample(student.noise(seed), conditioning, student.cfg.gradient_steps, return_prefix=True)
        del prefix_image
        if prefix is None:
            raise ValueError('Numerical derivative requires a nonempty differentiable suffix')
        prefix = prefix.detach()
        for enabled in (False, True):
            student.cfg.activation_checkpointing = enabled
            model.use_checkpoint = enabled
            trace = GradientTrace()
            image = student.sample(student.noise(seed), conditioning, student.cfg.gradient_steps,
                                   fixed_prefix=prefix, trace=trace)
            feature = model.encode_images(image, trace=trace)
            scalar = (feature * cotangent.to(feature)).sum()
            grads = torch.autograd.grad(scalar, parameters + trace.leaves, allow_unused=True)[:len(parameters)]
            grads = [torch.zeros_like(p) if g is None else g.detach() for p, g in zip(parameters, grads)]
            for g in grads:
                require_finite(g, 'numerical-check VJP')
            report['checkpoint_on' if enabled else 'checkpoint_off'] = dict(
                scalar=float(scalar.detach()), stages=trace.values,
                modules=module_gradient_norms(names, grads))
            if reference is None:
                reference = grads
            else:
                report['checkpoint_gradient_difference'] = compare_features(
                    torch.cat([g.flatten() for g in reference]), torch.cat([g.flatten() for g in grads]))
            del scalar, feature, image, grads
        norm = sum(g.double().square().sum() for g in reference).sqrt()
        if norm == 0:
            report['finite_difference'] = {'status': 'zero gradient; no direction to test'}
        else:
            direction = [g / norm.to(g) for g in reference]
            analytic = sum(float((g.double() * d.double()).sum()) for g, d in zip(reference, direction))
            checks = []
            for step in step_sizes:
                values = []
                for sign in (-1, 1):
                    with torch.no_grad():
                        for p, initial, d in zip(parameters, before, direction):
                            p.copy_(initial + sign * step * d)
                    image = student.sample(student.noise(seed), conditioning, student.cfg.gradient_steps, fixed_prefix=prefix)
                    with torch.no_grad():
                        values.append(float((model.encode_images(image.detach()) * cotangent).sum()))
                    del image
                numerical = (values[1] - values[0]) / (2 * step)
                checks.append(dict(step_size=step, analytic=analytic, finite_difference=numerical,
                                   absolute_error=abs(analytic - numerical),
                                   relative_error=abs(analytic - numerical) / max(abs(analytic), abs(numerical), 1e-12)))
            report['finite_difference'] = checks
        report['prefix_policy'] = 'Unperturbed detached prefix reused for every forward/perturbation'
        return report
    finally:
        with torch.no_grad():
            for p, initial in zip(parameters, before):
                p.copy_(initial)
        student.cfg.activation_checkpointing = original_checkpointing
        model.use_checkpoint = original_feature_checkpointing


if __name__ == '__main__':
    main()
