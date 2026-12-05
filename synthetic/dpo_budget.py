"""Predeclared compute follow-up: extend every DPO grid setting to 12,000 steps.

Motivated by ~10x cheaper DPO updates observed in the pilot. Repeats the initial
1,200 steps and verifies their model hashes before reporting longer endpoints.
No hyperparameter is picked using test outcomes.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import platform
import resource
import time

import torch

from .benchmark import Evaluator, tensor_hash
from .dpo import train
from .focused import preference_pool
from .models import Denoiser, freeze
from .run import Log, fingerprint, load_state, save_json
from .world import World


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--directory', default='results/benchmark')
    p.add_argument('--seed', type=int, required=True)
    p.add_argument('--steps', type=int, default=12000)
    args = p.parse_args()
    root = Path(args.directory)
    source = root/f'seed{args.seed}'
    locked = json.loads((source/'protocol.json').read_text())
    cfg, protocol = locked['base_config'], locked['protocol']
    prior = json.loads((source/'summary.json').read_text())
    focused = Path(protocol['source_directory'])/f'seed{args.seed}'
    old = json.loads((focused/'protocol.json').read_text())['protocol']
    generator_dir = Path(old.get('generator_sources', {}).get(str(args.seed), str(focused/'generators')))
    out = root/f'compute_followup/seed{args.seed}'
    out.mkdir(parents=True, exist_ok=True)
    settings = {'parent_protocol': locked, 'steps': args.steps,
                'reason': 'DPO updates are approximately ten times cheaper than reverse-sampler OT updates; extend the entire fixed grid, not test-selected candidates.'}
    if (out/'protocol.json').exists() and json.loads((out/'protocol.json').read_text()) != settings:
        raise ValueError('Compute-follow-up protocol differs')
    save_json(out/'protocol.json', settings)
    if (out/'summary.json').exists():
        print('Already complete:', out)
        return
    log, start = Log(out), time.monotonic()
    torch.set_num_threads(cfg['threads'])
    world = World(cfg)
    def load_model(kind, path):
        model = Denoiser(cfg['dim'], cfg[kind+'_hidden'], cfg[kind+'_depth'])
        model.load_state_dict(load_state(path, 'cpu'))
        return freeze(model)
    original = load_model('student', generator_dir/'checkpoints/student.pt')
    original_hash = fingerprint(original)
    pools, _ = preference_pool(world, cfg, protocol['preference_pool_size'])
    data = tuple(t[:protocol['preference_pairs']] for t in pools['train'][:4])
    assert tensor_hash(data)==json.loads((source/'data.json').read_text())['observed_data_sha256']
    dpo = protocol['dpo']
    endpoints = []
    for beta in dpo['betas']:
        for lr in dpo['learning_rates']:
            name = f'dpo_b{beta:g}_lr{lr:g}'
            recipe = {k: dpo[k] for k in ['batch_pairs', 'timesteps', 'validation_draws']}
            recipe.update(beta_dpo=beta, lr=lr, steps=[1200, args.steps])
            result = train(original, data, pools['val'][:4], recipe, cfg['seed'], out/name, log)
            old_training = json.loads((source/'conditions'/name/'training.json').read_text())
            expected = next(e for e in old_training['endpoints'] if e['step']==1200)
            actual = next(e for e in result['endpoints'] if e['step']==1200)
            assert expected['model_hash']==actual['model_hash'], 'Early DPO checkpoint did not reproduce'
            final = next(e for e in result['endpoints'] if e['step']==args.steps)
            endpoints.append({'name': name+f'_s{args.steps}', 'family': 'dpo', 'steps': args.steps,
                              'beta_dpo': beta, 'lr': lr, 'checkpoint': final['checkpoint'],
                              'validation': final['validation'], 'adaptation_seconds': final['wall_seconds']})
    selected = min(endpoints, key=lambda e: e['validation']['expected_noisy_nll'])
    selection = {str(args.steps): {'name': selected['name'], 'validation': selected['validation']}}
    save_json(out/'selection.json', selection)
    # Models and geometry below are used ONLY for evaluation.
    teacher = load_model('teacher', generator_dir/'checkpoints/teacher.pt')
    u = load_state(source/'geometry.pt', 'cpu')['U']
    evaluator = Evaluator(world, original, teacher, cfg, u, protocol['eval_samples'], protocol['eval_projections'])
    rows = []
    for entry in endpoints:
        model = load_model('student', entry['checkpoint'])
        metrics = evaluator.model(model)
        rows.append({**entry, 'seed': args.seed, 'metrics': metrics,
                     'selected_on_validation': entry['name']==selected['name']})
        log('budget_evaluation', name=entry['name'], teacher_error=metrics['normalized_teacher_error'],
            preservation_error=metrics['normalized_preservation_error'], gap_closed=metrics['teacher_gap_closed'])
    assert fingerprint(original)==original_hash==prior['frozen_hashes']['original']
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/(1024**2 if platform.system()=='Darwin' else 1024)
    save_json(out/'summary.json', {'status': 'complete', 'seed': args.seed, 'results': rows,
                                  'selection': selection, 'early_checkpoints_reproduced': True,
                                  'wall_seconds': time.monotonic()-start, 'peak_process_memory_mib': peak})
    log('complete', endpoints=len(rows), seconds=time.monotonic()-start, peak_process_memory_mib=peak)


if __name__ == '__main__':
    main()
