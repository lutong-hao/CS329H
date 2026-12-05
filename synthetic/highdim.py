"""Larger CPU experiment using the existing OT, penalty and DPO implementations."""
from __future__ import annotations

import argparse
import fcntl
import json
from pathlib import Path
import platform
import resource
import time

import torch

from .adaptive import broad_world, gradient_quality, quality
from .benchmark import Evaluator, tensor_hash
from .dpo import train as train_dpo
from .dpo_large import select_candidate
from .efficiency import ValidationEvaluator, budget_anchors, fit_trajectory, select_penalty
from .focused import preference_pool, train_reward
from .models import Denoiser, freeze
from .run import Log, checkpoint, draw_model, fingerprint, fit_diffusion, load_state, save_json
from .transport import fit_geometry
from .world import World


class MemoryBoundWorld(World):
    """Same oracle metrics without allocating [contexts,samples,catalog,dim]."""
    def stats(self, x, c):
        utility = self.utility(x, c[:, None])
        active, other = x @ self.U, x @ self.V
        def distances(points, prototypes):
            return (points.square().sum(-1, keepdim=True) + prototypes.square().sum(-1)
                    - 2 * points @ prototypes.T).clamp_min(0)
        ds = distances(other, self.styles @ self.V)
        dc = distances(active, self.content @ self.U)
        style_id = ds.argmin(-1)
        freq = torch.stack([(style_id == j).float().mean() for j in range(len(self.styles))])
        return {'true_utility': utility.mean().item(), 'utility_std': utility.std().item(),
                'style_frequencies': freq.tolist(), 'style_distance_to_catalog': ds.min(-1).values.mean().item(),
                'content_distance_to_catalog': dc.min(-1).values.mean().item(),
                'content_variance': active.var(1).mean().item()}


def generator_readiness(world, models, cfg, protocol):
    c = world.contexts['val']
    result = {}
    torch.manual_seed(cfg['seed'] + 4101)
    with torch.no_grad():
        for kind, model in models.items():
            generated = draw_model(model, c, cfg['eval_samples'], cfg)
            target = world.sample(c, kind, cfg['eval_samples'])
            actual, reference = world.stats(generated, c), world.stats(target, c)
            tv = .5 * sum(abs(a-b) for a, b in zip(actual['style_frequencies'], cfg[kind + '_style']))
            ratio = actual['content_variance'] / reference['content_variance']
            distance_ratio = actual['style_distance_to_catalog'] / reference['style_distance_to_catalog']
            gate = protocol['generator_gate']
            lo, hi = gate['content_variance_ratio']
            result[kind] = {'generated': actual, 'population_sample': reference, 'style_tv': tv,
                'content_variance_ratio': ratio, 'style_distance_ratio': distance_ratio,
                'passed': tv <= gate['max_style_tv'] and lo <= ratio <= hi and
                          distance_ratio <= gate['max_style_distance_ratio']}
    result['teacher_utility_gap'] = result['teacher']['generated']['true_utility'] - result['student']['generated']['true_utility']
    result['passed'] = result['teacher_utility_gap'] > 0 and all(result[k]['passed'] for k in models)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', default='configs/cloud_128d.json')
    parser.add_argument('--output', default='results/cloud_128d')
    parser.add_argument('--seed', type=int, required=True)
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    protocol = json.loads(Path(args.config).read_text())
    cfg = dict(protocol['base_config'], seed=args.seed)
    if args.smoke:
        # Retain configured dimensionality to exercise tensor shapes, not model quality.
        cfg.update(train_contexts=8, val_contexts=4, test_contexts=4, catalog_size=16,
            eval_pairs=32, reward_hidden=32, reward_steps=2, teacher_hidden=32, teacher_steps=2,
            student_hidden=32, student_steps=2, pretrain_batch=16, sample_steps=4,
            anchors=16, teacher_bank=16, eval_samples=16, log_every=2, adapt_log_every=2, threads=2)
        protocol.update(preference_pairs=64, reward_contexts=16, teacher_budgets=[4, 16],
                        penalties=[.1], ot_steps=[2], validation_samples=16, eval_projections=16)
        protocol['dpo'] = dict(protocol['dpo'], betas=[10.], learning_rates=[.0001],
                               batch_pairs=16, validation_draws=1, steps=[2])
    out = Path(args.output) / f'seed{args.seed}'
    out.mkdir(parents=True, exist_ok=True)
    (out / 'checkpoints').mkdir(exist_ok=True)
    lock = (out / '.run.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX)
    settings = {'protocol': protocol, 'base_config': cfg, 'smoke': args.smoke}
    if (out / 'protocol.json').exists() and json.loads((out / 'protocol.json').read_text()) != settings:
        raise ValueError('Protocol changed; use a new output directory')
    save_json(out / 'protocol.json', settings)
    if (out / 'summary.json').exists():
        print('Already complete:', out)
        return
    started, log = time.monotonic(), Log(out)
    torch.set_num_threads(cfg['threads'])
    world = MemoryBoundWorld(cfg)
    paired_world = None
    if protocol.get("project_world_from_dim"):
        from .oracle_replay import paired_worlds
        paired_world, world, projection = paired_worlds(cfg, protocol["project_world_from_dim"])
    log('start', dim=cfg['dim'], rank=cfg['rank'], torch=torch.__version__, smoke=args.smoke)
    teacher = fit_diffusion(world, cfg, 'teacher', out, log)
    original = fit_diffusion(world, cfg, 'student', out, log)
    readiness = generator_readiness(world, {'teacher': teacher, 'student': original}, cfg, protocol)
    save_json(out / 'readiness.json', readiness)
    gate_required = protocol.get('require_generator_ready', True) and not args.smoke
    log('readiness', passed=readiness['passed'], gate_required=gate_required,
        teacher_utility_gap=readiness['teacher_utility_gap'], diagnostics=readiness)
    if not readiness['passed'] and gate_required:
        save_json(out / 'stopped.json', {'reason': 'Generator quality gate failed; no adaptation or test selection performed.',
                                      'readiness': readiness})
        raise RuntimeError('Generator quality gate failed. Retained failed pilot; inspect readiness.json.')
    if not readiness['passed']:
        log('readiness_warning', message='Generator diagnostics failed; continuing as configured.')

    # Catalog validation is shared by reward and DPO. Train on broad support.
    catalog = wider = None
    if paired_world is None:
        catalog, _ = preference_pool(world, cfg, 1)
        wider = broad_world(world, protocol['reward_contexts'], protocol['reward_item_noise'])
        pools, uniforms = preference_pool(wider, cfg, protocol['preference_pairs'])
        pools['val'], pools['test'] = catalog['val'], catalog['test']
    else:
        # Use identical comparisons, including Bernoulli labels, in both dimensions.
        catalog64, _ = preference_pool(paired_world, cfg, 1)
        wider64 = broad_world(paired_world, protocol['reward_contexts'], protocol['reward_item_noise'])
        pairs64, uniforms = preference_pool(wider64, cfg, protocol['preference_pairs'])
        pairs64['val'], pairs64['test'] = catalog64['val'], catalog64['test']
        pools = {split: tuple(t @ projection for t in row[:3]) + tuple(row[3:])
                 for split, row in pairs64.items()}
        source_hash = tensor_hash(pairs64['train'][:4])
        expected = json.loads((Path(protocol['pair_hash_source']) / f'seed{args.seed}' / 'data.json').read_text())
        assert source_hash == expected['observed_train_sha256']
        save_json(out / 'projection.json', {'source_dim': paired_world.cfg['dim'],
                  'source_pairs_sha256': source_hash, 'same_pair_labels': True})
        del catalog64, wider64, pairs64
    observed_hash = tensor_hash(pools['train'][:4])
    save_json(out / 'data.json', {'observed_train_sha256': observed_hash,
        'validation_sha256': tensor_hash(pools['val'][:4]), 'training_comparisons': protocol['preference_pairs'],
        'validation_comparisons': cfg['eval_pairs'], 'reward_contexts': protocol['reward_contexts'],
        'teacher_budgets': [{'per_context': n, 'ot_teacher_outputs': (cfg['train_contexts'] + cfg['val_contexts']) * n,
          'dpo_goal_selection_teacher_outputs': cfg['train_contexts'] * min(n, cfg['anchors']//2) + cfg['val_contexts'] * n}
          for n in protocol['teacher_budgets']]})
    recipe = {'kind': 'mlp', 'pairs': protocol['preference_pairs']}
    reward, reward_metrics = train_reward(world, cfg, recipe, pools, uniforms, out / 'reward', log)
    frozen = {name: fingerprint(model) for name, model in [('original', original), ('teacher', teacher), ('reward', reward)]}
    del catalog, wider, uniforms
    c, vc = world.contexts['train'], world.contexts['val']
    maximum = max(protocol['teacher_budgets'])
    def noise(contexts, n, offset):
        return torch.randn(len(contexts), n, cfg['dim'], generator=torch.Generator().manual_seed(cfg['seed'] + offset))
    with torch.no_grad():
        bank = draw_model(teacher, c, maximum, cfg, noise(c, maximum, 3101))
        original_anchors = draw_model(original, c, cfg['anchors']//2, cfg, noise(c, cfg['anchors']//2, 3102))
        val_teacher = draw_model(teacher, vc, maximum, cfg, noise(vc, maximum, 3103))
        val_noise = noise(vc, protocol['validation_samples'], 3104)
        val_original = draw_model(original, vc, protocol['validation_samples'], cfg, val_noise)
    # Oracle diagnostic is recorded, never used to select or drop reward settings.
    audit_samples = torch.cat([val_teacher[:, :16], val_original[:, :16]], dim=1)
    audit = gradient_quality(world, reward, audit_samples, vc, cfg['k'])
    save_json(out / 'reward_quality.json', {'comparison_metrics': reward_metrics,
        'validation_calibration': quality(reward, pools['val']), 'generated_validation_gradients': audit,
        'note': 'Oracle diagnostics only; no gradient threshold filters this experiment.'})
    rows, choices, geometries, validators = [], [], {}, {}
    def load_model(path):
        model = Denoiser(cfg['dim'], cfg['student_hidden'], cfg['student_depth'])
        model.load_state_dict(load_state(path, 'cpu'))
        return freeze(model)
    for n in protocol['teacher_budgets']:
        geometry = fit_geometry(reward, budget_anchors(bank[:, :n], original_anchors), c, cfg['k'])
        geometries[n] = geometry
        directory = out / f'teacher_{n}'
        directory.mkdir(exist_ok=True)
        checkpoint(directory / 'geometry.pt', geometry)
        validator = ValidationEvaluator(vc, val_original, val_teacher[:, :n], val_noise, cfg,
            geometry['U'], protocol['eval_projections'], reward)
        validators[n] = validator
        for family in ['preference', 'euclidean']:
            for penalty in protocol['penalties']:
                run = fit_trajectory(world, original, bank[:, :n], geometry, cfg, family, penalty,
                    protocol['ot_steps'], directory / f'{family}_l{penalty:g}', log)
                for endpoint in run['endpoints']:
                    rows.append(dict(endpoint, seed=args.seed, teacher_samples=n, family=family, **{'lambda': penalty},
                                     validation=validator.model(load_model(endpoint['checkpoint']))))
            for step in protocol['ot_steps']:
                candidates = [r for r in rows if r['teacher_samples'] == n and r['family'] == family and r['step'] == step]
                chosen, feasible = select_penalty(candidates, protocol['preservation_cap'])
                choices.append({'family': family, 'teacher_samples': n, 'step': step, 'checkpoint': chosen['checkpoint'],
                    'validation': chosen['validation'], 'validation_feasible': feasible, 'lambda': chosen['lambda']})
        log('ot_budget_complete', teacher_samples=n)

    dpo_rows = []
    dpo = protocol['dpo']
    for beta in dpo['betas']:
        for lr in dpo['learning_rates']:
            local = {k: dpo[k] for k in ['batch_pairs', 'timesteps', 'validation_draws', 'steps']}
            local.update(beta_dpo=beta, lr=lr)
            run = train_dpo(original, pools['train'][:4], pools['val'][:4], local, cfg['seed'],
                out / f'dpo_b{beta:g}_lr{lr:g}', log)
            for endpoint in run['endpoints']:
                row = dict(endpoint, seed=args.seed, family='dpo', beta_dpo=beta, lr=lr)
                row['preference_validation'] = row.pop('validation')
                with torch.no_grad():
                    samples = draw_model(load_model(row['checkpoint']), vc, protocol['validation_samples'], cfg, val_noise)
                row['goal_validation'] = {str(n): v.measure(samples) for n, v in validators.items()}
                dpo_rows.append(row)
    assert tensor_hash(pools['train'][:4]) == observed_hash
    for step in dpo['steps']:
        candidates = [r for r in dpo_rows if r['step'] == step]
        chosen, _ = select_candidate(candidates)
        choices.append({'family': 'dpo', 'selector': 'native', 'teacher_samples': 0, 'step': step,
                        'checkpoint': chosen['checkpoint'], 'validation': chosen['preference_validation']})
        for n in protocol['teacher_budgets']:
            candidates_n = [dict(r, validation=r['goal_validation'][str(n)]) for r in candidates]
            chosen, feasible = select_candidate(candidates_n, protocol['preservation_cap'])
            choices.append({'family': 'dpo', 'selector': 'goal_aware', 'teacher_samples': n, 'step': step,
                'checkpoint': chosen['checkpoint'], 'validation': chosen['validation'], 'validation_feasible': feasible})
    rows += dpo_rows
    save_json(out / 'selection.json', {'criterion': protocol['selection'], 'choices': choices})
    save_json(out / 'validation.json', rows)
    log('selection_locked', endpoints=len(rows), choices=len(choices))
    del pools, bank, original_anchors, val_teacher, val_original
    evaluator = Evaluator(world, original, teacher, cfg, geometries[maximum]['U'], cfg['eval_samples'], protocol['eval_projections'])
    references = {name: evaluator.measure(x) for name, x in [('original', evaluator.original), ('teacher', evaluator.teacher),
        ('original_fresh', evaluator.original_fresh), ('teacher_fresh', evaluator.teacher_fresh)]}
    for row in rows:
        row['metrics'] = evaluator.model(load_model(row['checkpoint']))
        row['metrics']['normalized_utility_error'] = row['metrics']['utility_w2_squared'] / references['original']['utility_w2_squared']
        save_json(out / 'evaluated_so_far.json', [r for r in rows if 'metrics' in r])
    assert frozen == {name: fingerprint(model) for name, model in [('original', original), ('teacher', teacher), ('reward', reward)]}
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024**2 if platform.system() == 'Darwin' else 1024)
    save_json(out / 'summary.json', {'status': 'complete', 'seed': args.seed, 'smoke': args.smoke,
        'results': rows, 'choices': choices, 'references': references, 'readiness': readiness,
        'frozen_hashes': frozen, 'wall_seconds': time.monotonic() - started, 'peak_rss_mib': peak})
    log('complete', endpoints=len(rows), peak_rss_mib=peak, seconds=time.monotonic() - started)


if __name__ == '__main__':
    main()
