"""Matched-comparison Diffusion-DPO baseline for the strong-reward study.

The diffusion loss is unchanged from synthetic.dpo. Teacher/reward access is
isolated to the explicitly teacher-aware validation selector and final audits.
"""
from __future__ import annotations

import argparse
import fcntl
import json
import math
from pathlib import Path
import platform
import resource
import time

import torch

from .adaptive import broad_world
from .benchmark import Evaluator, tensor_hash
from .dpo import train
from .efficiency import ValidationEvaluator
from .focused import preference_pool
from .models import Denoiser, Reward, freeze
from .run import Log, draw_model, fingerprint, load_state, save_json
from .world import World


def select_candidate(rows, cap=None, objective='teacher_error'):
    """Select on validation only; cap=None is ordinary preference-loss selection."""
    tie = lambda row: (row['beta_dpo'], row['lr'])
    if cap is None:
        return min(rows, key=lambda row: (row['preference_validation']['expected_noisy_nll'], *tie(row))), True
    eligible = [row for row in rows if row['validation']['preservation_error'] <= cap]
    if eligible:
        return min(eligible, key=lambda row: (row['validation'][objective], *tie(row))), True
    return min(rows, key=lambda row: (row['validation']['preservation_error'],
                                      row['validation'][objective], *tie(row))), False


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', default='configs/dpo_large.json')
    parser.add_argument('--output', default='results/dpo_large')
    parser.add_argument('--seed', type=int, required=True)
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    protocol = json.loads(Path(args.config).read_text())
    reward_source = Path(protocol['reward_source']) / f'seed{args.seed}'
    reward_settings = json.loads((reward_source / 'protocol.json').read_text())
    source = Path(reward_settings['protocol']['source_directory']) / f'seed{args.seed}'
    prior = json.loads((source / 'protocol.json').read_text())
    cfg = dict(prior['base_config'])
    if args.smoke:
        protocol.update(steps=[2, 4], betas=[1., 10.], learning_rates=[.0001],
                        teacher_samples_per_context=[4, 16], validation_samples=32,
                        eval_samples=32, eval_projections=32)
    out = Path(args.output) / f'seed{args.seed}'
    out.mkdir(parents=True, exist_ok=True)
    run_lock = (out / '.run.lock').open('a')
    fcntl.flock(run_lock, fcntl.LOCK_EX)
    settings = {'protocol': protocol, 'base_config': cfg, 'smoke': args.smoke}
    if (out / 'protocol.json').exists() and json.loads((out / 'protocol.json').read_text()) != settings:
        raise ValueError('Protocol changed; use a fresh output directory')
    save_json(out / 'protocol.json', settings)
    if (out / 'summary.json').exists():
        print('Already complete:', out)
        return
    torch.set_num_threads(cfg['threads'])
    log, started = Log(out), time.monotonic()
    world = World(cfg)
    generator_dir = Path(prior['protocol'].get('generator_sources', {}).get(str(args.seed), str(source / 'generators')))

    def load_model(kind, path):
        model = Denoiser(cfg['dim'], cfg[kind + '_hidden'], cfg[kind + '_depth'])
        model.load_state_dict(load_state(path, 'cpu'))
        return freeze(model)

    original = load_model('student', generator_dir / 'checkpoints/student.pt')
    recipe = reward_settings['protocol']['reward_recipes'][protocol['reward_name']]
    assert recipe['pool'] == 'broad'
    # Regenerate the exact observed dataset, not fresh comparisons with equal size.
    rp = reward_settings['protocol']
    catalog, _ = preference_pool(world, cfg, rp['preference_pool_size'])
    wider = broad_world(world, rp['broad_contexts'], rp['broad_item_noise'])
    pools, _ = preference_pool(wider, cfg, rp['preference_pool_size'])
    data = tuple(t[:recipe['pairs']] for t in pools['train'][:4])
    validation = catalog['val'][:4]
    expected = json.loads((reward_source / 'data.json').read_text())
    assert tensor_hash(data) == expected['broad_train_sha256']
    assert tensor_hash(validation) == expected['validation_sha256']
    save_json(out / 'data.json', {'observed_data_sha256': tensor_hash(data),
        'validation_sha256': tensor_hash(validation), 'training_comparisons': len(data[0]),
        'validation_comparisons': len(validation[0]), 'matches_strong_reward_data': True})
    # Discard oracle probabilities and unused generated pools before optimization.
    del pools, catalog, wider
    rows = []
    for beta in protocol['betas']:
        for lr in protocol['learning_rates']:
            name = f'dpo_b{beta:g}_lr{lr:g}'
            local = {k: protocol[k] for k in ['batch_pairs', 'timesteps', 'validation_draws', 'steps']}
            local.update(beta_dpo=beta, lr=lr)
            run = train(original, data, validation, local, cfg['seed'], out / name, log)
            for endpoint in run['endpoints']:
                row = dict(endpoint)
                row['preference_validation'] = row.pop('validation')
                rows.append(dict(row, seed=args.seed, candidate=name, beta_dpo=beta, lr=lr))
    del data, validation
    choices = []
    for step in protocol['steps']:
        chosen, _ = select_candidate([r for r in rows if r['step'] == step])
        choices.append({'seed': args.seed, 'selector': 'native', 'step': step,
                        'candidate': chosen['candidate'], 'teacher_outputs': 0,
                        'validation': chosen['preference_validation']})
    # Teacher and learned geometry enter only the alternative selection rule.
    teacher = load_model('teacher', generator_dir / 'checkpoints/teacher.pt')
    reward = Reward(cfg['dim'], recipe['hidden'])
    reward.load_state_dict(load_state(reward_source / 'rewards' / protocol['reward_name'] / 'reward.pt', 'cpu'))
    freeze(reward)
    frozen = {name: fingerprint(model) for name, model in [('original', original), ('teacher', teacher), ('reward', reward)]}
    efficiency = Path(protocol['efficiency_source']) / f'seed{args.seed}'
    efficiency_settings = json.loads((efficiency / 'protocol.json').read_text())
    assert cfg == efficiency_settings['base_config']
    previous = json.loads((efficiency / 'summary.json').read_text())
    assert frozen == previous['frozen_hashes']
    vc = world.contexts['val']
    def noise(n, offset):
        return torch.randn(len(vc), n, cfg['dim'], generator=torch.Generator().manual_seed(cfg['seed'] + offset))
    with torch.no_grad():
        # Generate the same maximal bank so each prefix exactly matches OT's.
        maximum = max(efficiency_settings['protocol']['teacher_samples_per_context'])
        teacher_bank = draw_model(teacher, vc, maximum, cfg, noise(maximum, 3103))
        val_noise = noise(protocol['validation_samples'], 3104)
        val_original = draw_model(original, vc, protocol['validation_samples'], cfg, val_noise)
    assert tensor_hash([teacher_bank]) == json.loads((efficiency / 'data.json').read_text())['max_validation_bank_sha256']
    validators, geometries = {}, {}
    for n in protocol['teacher_samples_per_context']:
        geometry = load_state(efficiency / f'teacher_{n}/geometry.pt', 'cpu')
        geometries[n] = geometry
        validators[n] = ValidationEvaluator(vc, val_original, teacher_bank[:, :n].clone(), val_noise,
            cfg, geometry['U'], protocol['eval_projections'], reward)
    for row in rows:
        model = load_model('student', row['checkpoint'])
        with torch.no_grad():
            samples = draw_model(model, vc, protocol['validation_samples'], cfg, val_noise)
        row['goal_validation'] = {str(n): validator.measure(samples) for n, validator in validators.items()}
    for n in protocol['teacher_samples_per_context']:
        for step in protocol['steps']:
            candidates = [dict(r, validation=r['goal_validation'][str(n)]) for r in rows if r['step'] == step]
            for cap in protocol['preservation_caps']:
                for objective in protocol['selection_objectives']:
                    key = 'teacher_error' if objective == 'content' else 'utility_error'
                    chosen, feasible = select_candidate(candidates, cap, key)
                    choices.append({'seed': args.seed, 'selector': 'goal_aware', 'step': step,
                        'teacher_samples': n, 'candidate': chosen['candidate'], 'objective': objective,
                        'preservation_cap': cap, 'validation_feasible': feasible, 'validation': chosen['validation'],
                        'teacher_outputs': len(world.contexts['train']) * min(n, cfg['anchors'] // 2) + len(vc) * n})
    # Persist every decision before constructing the test evaluator.
    save_json(out / 'selection.json', {'criterion': protocol['selection'], 'choices': choices})
    save_json(out / 'validation.json', rows)
    log('selection_locked', candidates=len(rows), choices=len(choices))
    evaluator = Evaluator(world, original, teacher, cfg, geometries[max(geometries)]['U'],
                          protocol['eval_samples'], protocol['eval_projections'])
    references = {name: evaluator.measure(x) for name, x in [('original', evaluator.original),
        ('teacher', evaluator.teacher), ('original_fresh', evaluator.original_fresh), ('teacher_fresh', evaluator.teacher_fresh)]}
    if not args.smoke:
        for name, metrics in references.items():
            for key in ['utility_w2_squared', 'normalized_teacher_error', 'normalized_preservation_error', 'true_utility']:
                assert math.isclose(metrics[key], previous['references'][name][key], rel_tol=1e-6, abs_tol=1e-7), (name, key)
    for row in rows:
        row['metrics'] = evaluator.model(load_model('student', row['checkpoint']))
        row['metrics']['normalized_utility_error'] = row['metrics']['utility_w2_squared'] / references['original']['utility_w2_squared']
        row['training_pair_presentations'] = row['step'] * protocol['batch_pairs']
    assert frozen == {name: fingerprint(model) for name, model in [('original', original), ('teacher', teacher), ('reward', reward)]}
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024**2 if platform.system() == 'Darwin' else 1024)
    save_json(out / 'summary.json', {'status': 'complete', 'seed': args.seed, 'results': rows, 'choices': choices,
        'references': references, 'frozen_hashes': frozen, 'matched_test_references': not args.smoke,
        'peak_rss_mib': peak, 'wall_seconds': time.monotonic() - started})
    log('complete', endpoints=len(rows), peak_rss_mib=peak, seconds=time.monotonic() - started)


if __name__ == '__main__':
    main()
