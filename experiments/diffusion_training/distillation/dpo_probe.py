"""Read-only, fixed-bank Diffusion-DPO checkpoint diagnostic.

This measures denoising preference learning on cached teacher images. It is not
generated-image reward evaluation, training, or an untouched final test.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
import math
import os
from pathlib import Path
import random
import statistics
import time

from . import dpo
from .config import Config, fingerprint


def stable_seed(*parts):
    return int.from_bytes(hashlib.sha256(':'.join(map(str, parts)).encode()).digest()[:8], 'little') % (2**63 - 1)


def spread_indices(population, requested):
    if type(requested) is not int or not 1 <= requested <= population:
        raise ValueError('Prompt count must be positive and no larger than its split')
    return [(2 * i + 1) * population // (2 * requested) for i in range(requested)]


def make_plan(rows, preferences, scores, cfg, *, train_prompts=16, dev_prompts=0,
              pairs_per_prompt=4, draws=8, seed=20261203):
    """Predeclare all selections independently of model predictions or margins."""
    from .prompt_sampling import PromptSampler
    if cfg.prompt_sampling != 'shuffled_epochs':
        raise ValueError('Probe requires a reproducible shuffled first training epoch')
    for name, value in [('pairs_per_prompt', pairs_per_prompt), ('draws', draws)]:
        dpo.positive(value, name, integer=True)
    if (draws > 32 or pairs_per_prompt > 32 or type(dev_prompts) is not int or not 0 <= dev_prompts <= 64
            or type(train_prompts) is not int or not 1 <= train_prompts <= 64):
        raise ValueError('Bounded probe allows <=32 draws/pairs and nonnegative development count')
    groups = dpo.preference_groups(preferences, rows, 'bank_cover')
    sampler = PromptSampler(len(groups), cfg.seed, cfg.prompt_sampling)
    ordered = [groups[sampler.draw(i)] for i in range(len(groups))]
    selected = [('train', pos, ordered[pos]) for pos in spread_indices(len(ordered), train_prompts)]
    if dev_prompts:
        heldout = [row for row in rows if row['split'] == 'heldout']
        for position in spread_indices(len(heldout), dev_prompts):
            row = heldout[position]
            values = scores[row['prompt_id'], :len(row['images'])].tolist()
            indices, retry = dpo.bank_cover_indices(values, seed=cfg.seed, prompt_id=row['prompt_id'])
            group = []
            for pair_index, pair in enumerate(indices):
                pair_scores = [values[i] for i in pair]
                group.append(dict(prompt_id=row['prompt_id'], pair_index=pair_index,
                    image_indices=pair, scores=pair_scores, winner=dpo.preference_winner(pair_scores),
                    image_sha256=[row['image_sha256'][i] for i in pair], pairing_retry=retry))
            selected.append(('development', position, group))
    plan = []
    for split, position, group in selected:
        if len(group) < pairs_per_prompt:
            raise ValueError('Selected prompt has fewer cover pairs than requested; no silent padding')
        pid = group[0]['prompt_id']
        chosen = sorted(random.Random(stable_seed(seed, split, pid, 'pairs')).sample(range(len(group)), pairs_per_prompt))
        for pair_index in chosen:
            pref = group[pair_index]
            pair_scores = [float(x) for x in scores[pid, pref['image_indices']].tolist()]
            if pref['scores'] != pair_scores or pref['winner'] != dpo.preference_winner(pair_scores):
                raise ValueError('Preference label/score disagrees with frozen tensor cache')
            plan.append(dict(split=split, order_position=position, prompt_id=pid,
                pair_index=pref['pair_index'], image_indices=pref['image_indices'],
                image_sha256=pref['image_sha256'], scores=pair_scores, winner=pref['winner'],
                score_margin=abs(pair_scores[0] - pair_scores[1]),
                draw_seeds=[stable_seed(seed, split, pid, pref['pair_index'], j, 'draw') for j in range(draws)]))
    return plan


def fixed_inputs(mean, std, winner, draw_seed, stratum, draws, scheduler, *, device, scaling_factor=1.0):
    """Independent posterior draws; shared pair epsilon and stratified timestep."""
    import torch
    if mean.shape != std.shape or mean.ndim != 4 or mean.shape[0] != 2 or type(winner) is not int or winner not in (0, 1):
        raise ValueError('Expected two posterior image tensors and a winner index')
    if not torch.isfinite(mean).all() or not torch.isfinite(std).all() or bool((std < 0).any()):
        raise ValueError('Invalid frozen posterior statistics')
    rng = torch.Generator(device='cpu').manual_seed(draw_seed)
    latent = (mean + std * torch.randn(mean.shape, generator=rng, dtype=torch.float32)) * scaling_factor
    latent = latent[[winner, 1 - winner]].to(device)
    total = scheduler.config.num_train_timesteps
    if not 0 <= stratum < draws <= total:
        raise ValueError('Invalid timestep stratum')
    low, high = stratum * total // draws, (stratum + 1) * total // draws
    timestep = int(torch.randint(low, high, (1,), generator=rng))
    noise = torch.randn((1, *latent.shape[1:]), generator=rng, dtype=torch.float32).repeat(2, 1, 1, 1).to(device)
    timesteps = torch.tensor([timestep, timestep], device=device)
    return scheduler.add_noise(latent, noise, timesteps), noise, timesteps


def draw_metrics(current, reference, beta):
    loss, logits = dpo.diffusion_dpo_loss(current, reference, beta)
    margin = ((current[:, 0] - current[:, 1]) - (reference[:, 0] - reference[:, 1])).item()
    logit = float(logits.item())
    return dict(loss=float(loss.item()), logit=logit, relative_mse_margin=margin,
                implicit_accuracy=float(logit > 0) + 0.5 * float(logit == 0),
                winner_mse=float(current[0, 0]), loser_mse=float(current[0, 1]),
                reference_winner_mse=float(reference[0, 0]), reference_loser_mse=float(reference[0, 1]))


def softplus_negative(value):
    return max(-value, 0) + math.log1p(math.exp(-abs(value)))


def summarize(draw_records):
    """Preserve the difference between stochastic DPO loss and MC ranking."""
    grouped = defaultdict(list)
    for record in draw_records:
        grouped[(record['split'], record['prompt_id'], record['pair_index'])].append(record)
    pairs = []
    for (split, pid, pair), records in sorted(grouped.items()):
        records.sort(key=lambda row: row['draw'])
        if len({row['draw'] for row in records}) != len(records):
            raise ValueError('Duplicate pair draw')
        logits = [r['logit'] for r in records]
        mean_logit = statistics.mean(logits)
        # Alternating strata each span the complete timestep range; first-half
        # strata would confound sample count with a restricted timestep range.
        even = statistics.mean(logits[::2])
        odd = statistics.mean(logits[1::2]) if len(logits) > 1 else even
        mean_loss = statistics.mean(r['loss'] for r in records)
        pairs.append(dict(split=split, prompt_id=pid, pair_index=pair, draws=len(records),
            score_margin=records[0]['score_margin'], mean_logit=mean_logit,
            mean_draw_loss=mean_loss, loss_of_mean_logit=softplus_negative(mean_logit),
            jensen_gap=mean_loss - softplus_negative(mean_logit),
            mean_draw_accuracy=statistics.mean(r['implicit_accuracy'] for r in records),
            mc_preference_accuracy=float(mean_logit > 0) + 0.5 * float(mean_logit == 0),
            logit_std_across_strata=statistics.stdev(logits) if len(logits) > 1 else None,
            alternating_strata_mean_logits=[even, odd],
            alternating_strata_sign_agreement=((even > 0) - (even < 0)) == ((odd > 0) - (odd < 0)),
            mean_relative_mse_margin=statistics.mean(r['relative_mse_margin'] for r in records)))
    splits = {}
    for split in sorted({r['split'] for r in pairs}):
        selected = [r for r in pairs if r['split'] == split]
        prompts = defaultdict(list)
        for row in selected:
            prompts[row['prompt_id']].append(row)
        keys = ['mean_logit', 'mean_draw_loss', 'loss_of_mean_logit', 'jensen_gap',
                'mean_draw_accuracy', 'mc_preference_accuracy', 'alternating_strata_sign_agreement']
        splits[split] = dict(prompts=len(prompts), pairs=len(selected),
            **{key: statistics.mean(statistics.mean(r[key] for r in group) for group in prompts.values()) for key in keys})
    bins = []
    for split, draw in sorted({(r['split'], r['draw']) for r in draw_records}):
        selected = [r for r in draw_records if (r['split'], r['draw']) == (split, draw)]
        bins.append(dict(split=split, stratum=draw, samples=len(selected),
            timestep_min=min(r['timestep'] for r in selected), timestep_max=max(r['timestep'] for r in selected),
            **{key: statistics.mean(r[key] for r in selected) for key in ['loss', 'logit', 'implicit_accuracy']}))
    return dict(splits=splits, pairs=pairs, timestep_strata=bins)


def conditioning_effects(student, noisy, timesteps, conditioning, guidance):
    """Teacher-latent epsilon changes, not free-running generation effects."""
    import torch
    def predict(condition):
        return student.pipe.unet(noisy, timesteps, encoder_hidden_states=condition.repeat(2, 1, 1), return_dict=False)[0].float()
    with torch.no_grad():
        with student.original():
            original_negative, original_positive = predict(conditioning[:1]), predict(conditioning[1:])
        negative = predict(conditioning[:1]) - original_negative
        positive = predict(conditioning[1:]) - original_positive
        guided = guidance * positive + (1 - guidance) * negative
        denominator = float(positive.norm() * negative.norm())
        return dict(conditional_epsilon_change_rms=float(positive.square().mean().sqrt()),
            unconditional_epsilon_change_rms=float(negative.square().mean().sqrt()),
            cfg_epsilon_change_rms=float(guided.square().mean().sqrt()),
            conditional_unconditional_change_cosine=float((positive * negative).sum()) / denominator if denominator else None)


def validate_probe_config(record, cfg):
    if (record.get('schema_version') != 3 or record.get('pairing_policy') != 'bank_cover'
            or cfg.precision != 'fp32' or not cfg.strict_numerics
            or cfg.teacher_image_policy != 'student_resolution'
            or cfg.student_resolution not in dpo.MATCHED_RESOLUTIONS):
        raise ValueError('Probe requires strict FP32 schema3 bank-cover DPO with matched 256px or 512px score policy')


def run(args):
    import torch
    from .teacher_bank import counts
    from .numerics import strict_numerics
    from .clipping_diagnostic import fingerprint_state
    from .models import StudentSampler
    from peft import get_peft_model_state_dict, set_peft_model_state_dict
    from diffusers import DDPMScheduler

    root, output = args.run.resolve(), args.output.resolve()
    record = dpo.read_json(root / 'dpo-config.json')
    cfg = Config(**record['config'])
    source = Path(record['source_run']).resolve()
    if any(output == path or output.is_relative_to(path) or path.is_relative_to(output) for path in (root, source)):
        raise ValueError('Diagnostic output must not overlap DPO run or source')
    if output.exists():
        raise ValueError('Use a fresh diagnostic output directory')
    validate_probe_config(record, cfg)
    if cfg.output != str(root) or dpo.read_json(root / 'resolved-config.json') != cfg.to_dict():
        raise ValueError('DPO run path or resolved configuration changed')
    steps = args.steps or [cfg.updates]
    if len(set(steps)) != len(steps) or not 1 <= len(steps) <= 3:
        raise ValueError('Choose one to three distinct saved checkpoints')
    for name in ('HF_HUB_OFFLINE', 'HF_DATASETS_OFFLINE', 'TRANSFORMERS_OFFLINE'):
        os.environ[name] = '1'
    _, rows, hashes = dpo.validate_source(source, 'bank_cover', expected_config=cfg)
    if hashes != record['source_files'] or dpo.sha(root / 'preferences.jsonl') != record['preferences_sha256']:
        raise ValueError('DPO source or preferences changed')
    bank = torch.load(source / 'comparison-features.pt', map_location='cpu', weights_only=True)
    observed = counts(bank, required=True)
    mask = torch.tensor([r['split'] == 'train' for r in rows])
    if (not torch.equal(bank['train_mask'], mask) or not torch.equal(observed, torch.tensor([len(r['images']) for r in rows]))
            or bank['scores'].shape != bank['features'].shape[:2]):
        raise ValueError('Score-bank identity, counts, or shape mismatch')
    plan = make_plan(rows, dpo.read_rows(root / 'preferences.jsonl'), bank['scores'], cfg,
        train_prompts=args.train_prompts, dev_prompts=args.dev_prompts,
        pairs_per_prompt=args.pairs_per_prompt, draws=args.draws, seed=args.seed)
    del bank
    frozen = {str(source / name): value for name, value in hashes.items()}
    for name in ('dpo-config.json', 'resolved-config.json', 'preferences.jsonl'):
        frozen[str(root / name)] = dpo.sha(root / name)
    checkpoints = {}
    for step in steps:
        checkpoint = root / f'checkpoint-{step:06d}'
        metadata = dpo.verify_checkpoint(checkpoint, record, require_state=True)
        checkpoints[step] = (checkpoint, metadata)
        if dpo.read_json(checkpoint / 'checkpoint-integrity.json').get('geometry_sha256') != record['source_files']['geometry.pt']:
            raise ValueError('Checkpoint geometry binding differs from frozen source')
        for name in ('training-state.pt', 'pytorch_lora_weights.safetensors', 'dpo-checkpoint.json', 'config.json', 'checkpoint-integrity.json'):
            frozen[str(checkpoint / name)] = dpo.sha(checkpoint / name)
    for item in plan:
        row = rows[item['prompt_id']]
        for index, expected in zip(item['image_indices'], item['image_sha256']):
            image_path = dpo.image_path(source, row['images'][index])
            if dpo.sha(image_path) != expected:
                raise ValueError('Selected image bytes changed before diagnostic')
            frozen[str(image_path)] = expected
    code_files = ('dpo_probe.py', 'dpo.py', 'config.py', 'models.py', 'image_preprocessing.py',
                  'numerics.py', 'teacher_bank.py', 'prompt_sampling.py', 'integrity.py', 'clipping_diagnostic.py')
    output.mkdir(parents=True)
    report = dict(schema_version=1, status='running', run=str(root), source=str(source),
        config=cfg.to_dict(), beta=record['beta'], plan=plan, plan_sha256=fingerprint(plan),
        source_sha256=frozen, code_sha256={name: dpo.sha(Path(__file__).with_name(name)) for name in code_files},
        interpretation=[
            'This frozen-bank checkpoint diagnostic performs no optimizer update, backward pass, or generation.',
            'Training prompts diagnose fitting; optional development prompts diagnose transfer on a reused development split, never an untouched final test.',
            'Mean draw loss is the stochastic DPO objective; loss of mean logit is a different quantity. Their Jensen gap measures sampled noise/heterogeneity impact.',
            'MC preference accuracy is the sign of the averaged relative denoising margin, not PickScore win rate of generated images.',
            'One draw per equal timestep stratum; shared epsilon within each winner/loser pair, independent posterior samples per image. Draws are identical across checkpoints.',
            'Across-strata standard deviation combines timestep variation and noise; it is not a Monte Carlo standard error or confidence interval.',
            'Alternating-strata agreement is a small-sample stability diagnostic, not a calibrated significance test.',
            'Optional conditional/unconditional changes are measured on noisy teacher latents, not sampler trajectories.',
        ], checkpoints=[])
    started = time.monotonic()
    dpo.write_json(output / 'report.json', report)
    try:
        with strict_numerics(True) as policy, torch.no_grad():
            report['numerics'] = policy
            torch.manual_seed(cfg.seed)
            student = StudentSampler(cfg, trainable=True)
            report['environment'] = dict(torch=torch.__version__, cuda=torch.version.cuda,
                gpu=torch.cuda.get_device_name(student.device), precision=cfg.precision)
            scheduler = DDPMScheduler.from_config(student.scheduler.config)
            if scheduler.config.prediction_type != 'epsilon' or scheduler.config.num_train_timesteps % args.draws:
                raise ValueError('Require epsilon prediction and equal-sized timestep strata')
            versions = {name: p._version for name, p in student.pipe.unet.named_parameters() if not p.requires_grad}
            posteriors, conditions = {}, {}
            def inputs(item, draw):
                pid = item['prompt_id']; row = rows[pid]
                if pid not in conditions:
                    conditions[pid] = student.conditioning(row['prompt']).detach()
                encoded = []
                for index in item['image_indices']:
                    key = (pid, index)
                    if key not in posteriors:
                        pixels = dpo.image_tensor(dpo.image_path(source, row['images'][index]), cfg.student_resolution)
                        posterior = student.pipe.vae.encode((pixels * 2 - 1).to(student.device)).latent_dist
                        posteriors[key] = (posterior.mean.cpu(), posterior.std.cpu())
                    encoded.append(posteriors[key])
                mean, std = [torch.cat([value[i] for value in encoded]) for i in range(2)]
                noisy, target, times = fixed_inputs(mean, std, item['winner'], item['draw_seeds'][draw], draw,
                    args.draws, scheduler, device=student.device, scaling_factor=student.pipe.vae.config.scaling_factor)
                return noisy, target, times, conditions[pid]

            first = inputs(plan[0], 0)
            current, reference = dpo.denoising_errors(student, first[0], first[2], first[3][1:].repeat(2, 1, 1), first[1], checkpointing=False)
            zero_difference = float((current - reference).abs().max())
            zero = draw_metrics(current, reference, record['beta'])
            report['zero_adapter_check'] = dict(max_abs_mse_difference=zero_difference, **zero)
            if zero_difference != 0 or zero['logit'] != 0:
                raise ValueError('Fresh zero adapter and disabled reference disagree')
            first_reference = reference.clone()
            reference_hashes = {}
            for step in steps:
                checkpoint, metadata = checkpoints[step]
                state = torch.load(checkpoint / 'training-state.pt', map_location='cpu', weights_only=True)
                if (state['training_fingerprint'] != fingerprint(record) or state['config'] != record['config']
                        or state['step'] != step):
                    raise ValueError('Checkpoint state/config/step mismatch')
                fresh = get_peft_model_state_dict(student.pipe.unet)
                adapter = state['adapter']
                if set(fresh) != set(adapter) or any(fresh[k].shape != v.shape or v.dtype != torch.float32 or not torch.isfinite(v).all() for k, v in adapter.items()):
                    raise ValueError('Checkpoint adapter keys/shapes/dtypes/finiteness differ')
                set_peft_model_state_dict(student.pipe.unet, adapter, adapter_name='default')
                expected_hash = fingerprint_state(adapter)
                if fingerprint_state(get_peft_model_state_dict(student.pipe.unet)) != expected_hash:
                    raise ValueError('Installed adapter differs from saved training state')
                del state, adapter, fresh
                records = []
                draw_path = output / f'draws-{step:06d}.jsonl'
                for pair_number, item in enumerate(plan):
                    for draw in range(args.draws):
                        noisy, target, times, condition = inputs(item, draw)
                        current, reference = dpo.denoising_errors(student, noisy, times, condition[1:].repeat(2, 1, 1), target, checkpointing=False)
                        if pair_number == 0 and draw == 0 and not torch.equal(reference, first_reference):
                            raise ValueError('Disabled reference changed after loading checkpoint')
                        identity = (item['split'], item['prompt_id'], item['pair_index'], draw)
                        replay_hash = fingerprint_state([noisy, target, times, condition, reference])
                        if identity in reference_hashes and reference_hashes[identity] != replay_hash:
                            raise ValueError('Fixed inputs or disabled reference differ across checkpoints')
                        reference_hashes[identity] = replay_hash
                        entry = dict(step=step, split=item['split'], prompt_id=item['prompt_id'], pair_index=item['pair_index'],
                            draw=draw, timestep=int(times[0]), score_margin=item['score_margin'], input_reference_sha256=replay_hash,
                            **draw_metrics(current, reference, record['beta']))
                        if args.compare_unconditional:
                            entry['conditioning'] = conditioning_effects(student, noisy, times, condition, cfg.student_guidance)
                        records.append(entry); dpo.append(draw_path, entry)
                    print(json.dumps(dict(step=step, completed_pairs=pair_number + 1, total_pairs=len(plan), seconds=time.monotonic() - started)), flush=True)
                installed_hash = fingerprint_state(get_peft_model_state_dict(student.pipe.unet))
                if installed_hash != expected_hash or any(p._version != versions[name] for name, p in student.pipe.unet.named_parameters() if name in versions):
                    raise ValueError('Adapter or frozen UNet state changed during read-only forwards')
                if any(p.grad is not None for p in student.pipe.unet.parameters()):
                    raise ValueError('Read-only diagnostic unexpectedly populated parameter gradients')
                result = dict(step=step, adapter_tensor_sha256=installed_hash, adapter_file_sha256=metadata['adapter_sha256'],
                    adapter_unchanged=True, frozen_unet_versions_unchanged=True, reference_and_inputs_verified=True, draws_file=draw_path.name,
                    draws_sha256=dpo.sha(draw_path), **summarize(records))
                report['checkpoints'].append(result)
                dpo.write_json(output / 'report.json', report)
        report['source_unchanged'] = all(dpo.sha(path) == expected for path, expected in frozen.items())
        report['code_unchanged'] = all(dpo.sha(Path(__file__).with_name(name)) == value for name, value in report['code_sha256'].items())
        if not report['source_unchanged'] or not report['code_unchanged']:
            raise ValueError('Frozen source/checkpoint/code changed during diagnostic')
        report['status'] = 'complete'
    except BaseException as error:
        report.update(status='failed', error=f'{type(error).__name__}: {error}')
        raise
    finally:
        report['seconds'] = time.monotonic() - started
        dpo.write_json(output / 'report.json', report)
    return report


def parser():
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument('--run', type=Path, required=True)
    result.add_argument('--output', type=Path, required=True)
    result.add_argument('--steps', type=int, nargs='+', help='Saved checkpoint steps; default final checkpoint only')
    result.add_argument('--train-prompts', type=int, default=16)
    result.add_argument('--dev-prompts', type=int, default=0, help='Optional reused development diagnostic, not training')
    result.add_argument('--pairs-per-prompt', type=int, default=4)
    result.add_argument('--draws', type=int, default=8)
    result.add_argument('--seed', type=int, default=20261203)
    result.add_argument('--compare-unconditional', action='store_true', help='Four extra UNet forwards per pair draw; report epsilon changes on teacher latents')
    return result


if __name__ == '__main__':
    run(parser().parse_args())
