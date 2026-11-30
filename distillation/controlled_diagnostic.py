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


MODES = ('selective', 'global', 'mixture', 'euclidean', 'reward')


def digest(path):
    result = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            result.update(chunk)
    return result.hexdigest()


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')


def append_json(path, value):
    with Path(path).open('a') as stream:
        stream.write(json.dumps(value, allow_nan=False) + '\n')


def fixed_plan(total_prompts, count, seed, student_samples=2, teacher_samples=2):
    if type(count) is not int or not 1 <= count <= min(8, total_prompts):
        raise ValueError('Use between 1 and 8 existing training prompts')
    ids = random.Random(seed).sample(range(total_prompts), count)
    rows = []
    for prompt_id in ids:
        seeds = [int.from_bytes(hashlib.sha256(
            f'{seed}:controlled-fixed-v1:{prompt_id}:{j}'.encode()).digest()[:8], 'little') % (2**63 - 1)
                 for j in range(student_samples)]
        rows.append(dict(prompt_id=prompt_id, student_seeds=seeds, teacher_indices=list(range(teacher_samples))))
    return rows


def scheduled_prompt(plan, successful_updates):
    if not plan or successful_updates < 0:
        raise ValueError('A nonempty fixed plan and nonnegative update count are required')
    return plan[successful_updates % len(plan)]


def objective_name(mode):
    return {'global': 'global_transport', 'mixture': 'mixture_transport', 'selective': 'selective_transport', 'euclidean': 'euclidean_transport',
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
    source, output = args.source.resolve(), args.output.resolve()
    if output == source or output.is_relative_to(source):
        raise ValueError('Diagnostic output must be outside the immutable source run')
    if output.exists():
        raise FileExistsError('Diagnostic output already exists; choose a new directory')


def source_inputs(source):
    """Validate train-only ordering and protocol without importing GPU libraries."""
    source = Path(source).resolve()
    config_name = 'train-config.json' if (source / 'train-config.json').is_file() else 'resolved-config.json'
    required = (config_name, 'train-prompts.jsonl', 'protocol.json', 'geometry.pt', 'data/comparisons.jsonl')
    for name in required:
        path = source / name
        if not path.is_file() or not path.resolve().is_relative_to(source):
            raise ValueError(f'Missing or external source input: {name}')
    cfg = Config.load(source / config_name)
    if cfg.teacher_source != 'cached_comparisons':
        raise ValueError('Expected cached teacher geometry')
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
    if any(row.get('prompt_id') != i or len(row.get('images', [])) != cfg.teacher_samples for i, row in enumerate(training)):
        raise ValueError('Source training IDs/teacher pairs do not match geometry ordering')
    expected = protocol(cfg, prompts)
    if json.loads((source / 'protocol.json').read_text()) != expected:
        raise ValueError('Source protocol differs from its saved configuration')
    hashes = {name: digest(source / name) for name in required}
    if hashes['data/comparisons.jsonl'] != cfg.comparison_manifest_sha256:
        raise ValueError('Comparison manifest does not match the pinned source hash')
    return cfg, prompts, hashes


def run(args):
    validate_args(args)
    source, output = args.source.resolve(), args.output.resolve()
    cfg, prompts, hashes = source_inputs(source)
    source_protocol_hash = fingerprint(protocol(cfg, prompts))
    plan = fixed_plan(len(prompts), args.prompts, cfg.seed, args.student_samples, cfg.teacher_samples)
    if args.gradient_steps is not None and not 1 <= args.gradient_steps <= cfg.student_steps:
        raise ValueError('--gradient-steps must be within the source sampling schedule')
    cfg = replace(cfg, output=str(output), updates=args.updates,
                  learning_rate=args.learning_rate or cfg.learning_rate,
                  max_grad_norm=args.max_grad_norm or cfg.max_grad_norm,
                  gradient_steps=args.gradient_steps or cfg.gradient_steps,
                  preservation_weight=args.preservation_weight, student_batch=args.student_samples, teacher_batch=cfg.teacher_samples,
                  precision=args.precision or cfg.precision,
                  activation_checkpointing=(cfg.activation_checkpointing if args.checkpointing is None else args.checkpointing == "on"))
    output.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    report = dict(status='starting', diagnostic_only=True, mode=args.mode,
                  source=str(source), source_hashes=hashes, configuration=cfg.to_dict(),
                  plan=plan, initialization=('Exact shared initialization' if args.initialization else 'Fresh standard zero-effect LoRA'),
                  initialization_sha256=digest(args.initialization) if args.initialization else None,
                  schedule='One fixed prompt per successful update, deterministic round robin; fixed noises and all teacher targets',
                  optimizer_updates=0, evaluations=[], gradient_probes=[],
                  limitations=['These same training prompts and noises are optimized and evaluated; this is not held-out quality evidence.',
                               'VJPs differentiate only the configured final gradient_steps, not necessarily the entire denoising trajectory.',
                               'Modes change the objective and its scale. Reward mode is a positive control, not a controlled proof of comparative quality.',
                               'Component gradients are measured before clipping; a large norm or clipping fraction alone does not identify a failure cause.'])
    write_json(output / 'report.json', report)
    write_json(output / 'diagnostic-config.json', cfg.to_dict())
    try:
        for key in ('HF_HUB_OFFLINE', 'HF_DATASETS_OFFLINE', 'TRANSFORMERS_OFFLINE'):
            os.environ[key] = '1'
        import torch
        from .models import PickScoreFeatures, StudentSampler, require_cuda
        from .precision import scaled_optimizer_update
        from .probe import (compare_features, component_feature_gradients, gradient_statistics,
                            replay_parameter_gradients, require_finite)
        from .transport import Transport, preservation
        require_cuda(cfg)
        bank = torch.load(source / 'geometry.pt', map_location='cpu', weights_only=True)
        if bank['protocol_hash'] != source_protocol_hash:
            raise ValueError('Source geometry protocol hash differs from the saved inputs')
        if bank['teacher_features'].shape[:2] != (len(prompts), cfg.teacher_samples):
            raise ValueError('Source teacher bank does not match training prompt/pair counts')
        for name in ('U', 'root', 'teacher_features'):
            require_finite(bank[name], f'source {name}')
        torch.manual_seed(cfg.seed)
        torch.cuda.manual_seed_all(cfg.seed)
        rng = torch.Generator(device='cpu').manual_seed(cfg.seed)
        student, features = StudentSampler(cfg, trainable=True), PickScoreFeatures(cfg)
        parameters = student.parameters()
        if not parameters or any(parameter.dtype != torch.float32 for parameter in parameters):
            raise ValueError('Expected float32 LoRA master parameters')
        from .prepare import atomic_save
        from peft import get_peft_model_state_dict, set_peft_model_state_dict
        if args.initialization:
            initial = torch.load(args.initialization, map_location='cpu', weights_only=True)['adapter']
            current_state = get_peft_model_state_dict(student.pipe.unet)
            if set(initial) != set(current_state) or any(initial[k].shape != current_state[k].shape for k in initial):
                raise ValueError('Initialization adapter architecture differs')
            set_peft_model_state_dict(student.pipe.unet, initial, adapter_name='default')
        from .diagnostics import diversity, module_gradient_norms
        atomic_save({"adapter": {k: v.detach().cpu().clone() for k, v in get_peft_model_state_dict(student.pipe.unet).items()},
                     "torch_rng": torch.get_rng_state(), "cuda_rng": torch.cuda.get_rng_state_all()}, output / "initialization.pt")
        optimizer = torch.optim.AdamW(parameters, lr=cfg.learning_rate, weight_decay=0.0)
        scaler = torch.amp.GradScaler('cuda', enabled=cfg.precision == 'fp16', init_scale=1024.0)
        geometry = {name: bank[name].to('cuda') for name in ('U', 'root')}
        geometry["global_Hc"] = (bank["U"].double().T @ bank["H"].double() @ bank["U"].double()).float().to("cuda")
        transport = Transport(cfg.epsilon)
        global_transport = Transport(cfg.epsilon, "global")
        mixture_transport = Transport(cfg.epsilon, "mixture", cfg.local_metric_weight)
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
                              teacher=bank['teacher_features'][pid].to('cuda'))
        report['runtime'] = dict(torch=torch.__version__, cuda=torch.version.cuda,
                                 gpu=torch.cuda.get_device_name(0), precision=cfg.precision,
                                 parameter_dtype='float32', gradient_norm_reduction='float32 training; float64 CPU component probes')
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
            return dict(global_transport=global_transport(x[None], c['teacher'][None], geometry, ids),
                        mixture_transport=mixture_transport(x[None], c['teacher'][None], geometry, ids),
                        selective_transport=transport(x[None], c['teacher'][None], geometry, ids),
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
                    'student_diversity': diversity(x), 'original_diversity': diversity(c['original']),
                    'teacher_diversity': diversity(c['teacher']), 'pickscore': current, 'original_pickscore': original, 'pickscore_gain': current - original,
                    'teacher_pickscore': float(features.score(c['teacher'], c['text']).mean()),
                    'projected_drift_squared': float(((x - c['original']) @ geometry['U']).square().sum(-1).mean())}

        def evaluate(step, gradient_probe=False):
            records, sums, full_gradients = [], {}, None
            optimizer.zero_grad(set_to_none=True)
            for item in plan:
                pid = item['prompt_id']
                with torch.no_grad():
                    current = sample_features(item)
                    row = dict(prompt_id=pid, **metrics(current, pid))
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
                    def replay(seed):
                        c = cache[pid]['conditioning']
                        return features.encode_images(student.sample(student.noise(seed), c, cfg.gradient_steps))
                    grads, replayed, scaling = replay_parameter_gradients(
                        replay, item['student_seeds'], cotangents, parameters,
                        initial_scale=1024.0 if cfg.precision == 'fp16' else 1.0,
                        max_retries=10 if cfg.precision == 'fp16' else 0)
                    if args.numerics and step == 0:
                        from .probe import fixed_batch_numerics
                        row['fixed_prefix_numerics'] = fixed_batch_numerics(student, features, item['student_seeds'][0],
                            cache[pid]['conditioning'], cotangents['alignment'][:1])
                    row['replay'] = checked_replay(current, replayed, f'probe step {step} prompt {pid}')
                    row['component_gradients'] = gradient_statistics(grads['alignment'], grads['preservation'], cfg.preservation_weight)
                    row['component_gradients']['transport_label'] = objective_name(args.mode)
                    row['vjp_scaling'] = scaling
                    row['module_gradients'] = {name: module_gradient_norms(
                        [n for n, p in student.pipe.unet.named_parameters() if p.requires_grad], values)
                        for name, values in grads.items()}
                    row['reward_alignment'] = {name: gradient_statistics(values, grads['reward'], 1.0)['transport_preservation_cosine']
                        for name, values in grads.items() if name != 'reward'}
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
                    components=stats, negative_reward_gradient_norm=alignment['raw_preservation_norm'],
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
            delta = math.sqrt(sum(float((parameter.detach().cpu().double() - before).square().sum())
                                  for parameter, before in zip(parameters, before_parameters)))
            with torch.no_grad():
                after_metrics = metrics(sample_features(item), pid)
            torch.cuda.synchronize()
            row = dict(step=completed + 1, prompt_id=pid, student_seeds=item['student_seeds'],
                       scope='Single fixed training prompt, pre-update loss; post-update parameter delta',
                       **result['metrics'], same_batch_after=after_metrics, grad_norm=norm, clip_threshold=cfg.max_grad_norm,
                       clipping_factor=min(1.0, cfg.max_grad_norm / (norm + 1e-6)), parameter_delta_l2=delta,
                       replay=result['replay'], learning_rate=cfg.learning_rate,
                       seconds=time.monotonic() - step_start, peak_cuda_gib=torch.cuda.max_memory_allocated() / 2**30)
            append_json(output / 'train.jsonl', row)
            report['optimizer_updates'] = completed + 1
            probe_now = (completed + 1) % args.gradient_every == 0 or completed + 1 == args.updates
            if probe_now or (completed + 1) % args.evaluate_every == 0:
                evaluate(completed + 1, gradient_probe=probe_now)
        atomic_save({"optimizer": optimizer.state_dict(), "scaler": scaler.state_dict(),
                     "adapter": {k: v.detach().cpu().clone() for k, v in get_peft_model_state_dict(student.pipe.unet).items()},
                     "rng": rng.get_state(), "torch_rng": torch.get_rng_state(), "cuda_rng": torch.cuda.get_rng_state_all(),
                     "source_hashes": hashes, "configuration": cfg.to_dict()}, output / "final-state.pt")
        if args.save_final_adapter:
            from diffusers import StableDiffusionPipeline
            from diffusers.utils import convert_state_dict_to_diffusers
            from peft import get_peft_model_state_dict, set_peft_model_state_dict
        if args.initialization:
            initial = torch.load(args.initialization, map_location='cpu', weights_only=True)['adapter']
            current_state = get_peft_model_state_dict(student.pipe.unet)
            if set(initial) != set(current_state) or any(initial[k].shape != current_state[k].shape for k in initial):
                raise ValueError('Initialization adapter architecture differs')
            set_peft_model_state_dict(student.pipe.unet, initial, adapter_name='default')
            state = {name: value.detach().cpu().clone() for name, value in get_peft_model_state_dict(student.pipe.unet).items()}
            StableDiffusionPipeline.save_lora_weights(save_directory=str(output / 'adapter-final'),
                unet_lora_layers=convert_state_dict_to_diffusers(state), safe_serialization=True)
            write_json(output / 'adapter-final' / 'config.json', cfg.to_dict())
            write_json(output / 'adapter-final' / 'provenance.json', {
                'geometry_sha256': hashes['geometry.pt'],
                'comparison_manifest_sha256': hashes['data/comparisons.jsonl'],
                'comparison_features_sha256': digest(source / 'comparison-features.pt'),
                'adapter_sha256': digest(output / 'adapter-final' / 'pytorch_lora_weights.safetensors')})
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
    result.add_argument('--preservation-weight', type=float, default=0.0)
    result.add_argument('--updates', type=int, default=100, help='Successful updates, bounded at 200')
    result.add_argument('--prompts', type=int, default=4, help='Fixed training prompts, bounded at 8')
    result.add_argument('--evaluate-every', type=int, default=10)
    result.add_argument('--gradient-every', type=int, default=25)
    result.add_argument('--learning-rate', type=float)
    result.add_argument('--max-grad-norm', type=float)
    result.add_argument('--gradient-steps', type=int, help='Optional truncated-backprop cutoff; sampling schedule stays fixed')
    result.add_argument('--initialization', type=Path, help='Exact saved initialization.pt shared across controls')
    result.add_argument('--numerics', action='store_true', help='Trace and finite-difference check at initialization')
    result.add_argument('--student-samples', type=int, choices=(2, 4), default=4)
    result.add_argument('--precision', choices=('fp32', 'fp16', 'bf16'))
    result.add_argument('--checkpointing', choices=('on', 'off'))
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
