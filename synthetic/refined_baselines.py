"""Add matched Diffusion DPO and random teacher routing to the 64D OT sweep."""
import argparse
import fcntl
import itertools
import math
from pathlib import Path

import torch

from .adaptive import broad_world
from .benchmark import Evaluator, tensor_hash
from .dpo import train
from .focused import preference_pool
from .highdim import MemoryBoundWorld
from .refined_sweep import load_diffusion
from .reward_architecture import read
from .run import Log, draw_model, fingerprint, save_json


TEACHER_FRACTIONS = [0, .01, .03, .05, .1, .2, .3, .5, 1]


def plot_metrics(metrics):
    return {name: metrics[name] for name in ('teacher_gap_closed', 'normalized_preservation_error')}


def run(root, seed, dpo_steps=400):
    protocol = read(root / 'configs/cloud_64d_continue.json')
    cfg = dict(protocol['base_config'], seed=seed)
    assert cfg['dim'] == 64 and cfg['rank'] == 8
    torch.set_num_threads(cfg['threads'])
    name = f'seed{seed}'
    ot_dir = root / 'run' / name
    ot = read(ot_dir / 'summary.json')
    assert ot['status'] == 'complete' and ot['inputs']['updates'] == 400
    output_name = 'baselines400' if dpo_steps == 400 else f'baselines-dpo{dpo_steps}'
    out = root / output_name / name
    out.mkdir(parents=True, exist_ok=True)
    with (out / 'run.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        path = out / 'summary.json'
        if path.exists():
            return read(path)
        log = Log(out)
        world = MemoryBoundWorld(cfg)
        source = root / 'source' / name if seed < 3 else ot_dir
        models = {k: load_diffusion(cfg, k, source / 'checkpoints' / f'{k}.pt') for k in ('student','teacher')}
        for k, model in models.items():
            assert fingerprint(model) == ot['inputs'][k + '_sha256']
        log('matched_generators', seed=seed)
        # U is only used for an auxiliary projection diagnostic, which is discarded.
        evaluator = Evaluator(world, models['student'], models['teacher'], cfg, world.U,
                              cfg['eval_samples'], protocol['eval_projections'])
        rows = [dict(method=r['method'], penalty=r['lambda'], **plot_metrics(r['metrics'])) for r in ot['rows']]
        gen = torch.Generator().manual_seed(seed + 8103)
        uniform = torch.rand(evaluator.original.shape[:2], generator=gen)
        for fraction in TEACHER_FRACTIONS:
            samples = torch.where((uniform < fraction).unsqueeze(-1), evaluator.teacher, evaluator.original)
            metrics = plot_metrics(evaluator.measure(samples))
            if fraction in (0, 1):
                assert all(abs(value - fraction) < 1e-6 for value in metrics.values())
            rows.append(dict(method='mixture', teacher_probability=fraction, **metrics))
        log('measured_mixtures', seed=seed)
        dpo = protocol['dpo']
        grid = list(itertools.product(dpo['betas'], dpo['learning_rates']))
        # Both the historical benchmark and the refined MLP use these exact seeded pools.
        catalog, _ = preference_pool(world, cfg, 1)
        broad = broad_world(world, protocol['reward_contexts'], protocol['reward_item_noise'])
        pools, _ = preference_pool(broad, cfg, protocol['preference_pairs'])
        data, val = pools['train'][:4], catalog['val'][:4]
        assert all(t.shape == (200000, 64) for t in data[:3]) and len(data[3]) == 200000
        hashes = dict(observed_train_sha256=tensor_hash(data), validation_sha256=tensor_hash(val))
        if seed < 3:
            prior = read(source / 'summary.json')
            locked = read(source / 'protocol.json')
            assert locked['base_config'] == cfg and locked['protocol']['dpo'] == dpo
            assert locked['protocol']['eval_projections'] == protocol['eval_projections']
            assert prior['frozen_hashes']['original'] == ot['inputs']['student_sha256']
            assert prior['frozen_hashes']['teacher'] == ot['inputs']['teacher_sha256']
            recorded = read(root / 'baseline-inputs' / f'{name}.json')
            assert all(hashes[k] == recorded[k] for k in hashes)
            for role in ('original','teacher','original_fresh','teacher_fresh'):
                metrics = evaluator.measure(getattr(evaluator,role))
                for key in ('true_utility','normalized_preservation_error','teacher_gap_closed'):
                    assert math.isclose(metrics[key],prior['references'][role][key],rel_tol=2e-5,abs_tol=2e-6)
            endpoints = [r for r in prior['results'] if r['family'] == 'dpo' and r['step'] == dpo_steps]
            assert sorted((r['beta_dpo'],r['lr']) for r in endpoints) == sorted(grid)
            for r in endpoints:
                rows.append(dict(method='dpo', beta=r['beta_dpo'], lr=r['lr'], **plot_metrics(r['metrics'])))
        else:
            for beta, lr in grid:
                steps = sorted({400, dpo_steps})
                recipe = dict(dpo, steps=steps, beta_dpo=beta, lr=lr)
                training = train(models['student'], data, val, recipe, seed, out / f'dpo_b{beta:g}_lr{lr:g}', log)
                assert training['reference_hash'] == ot['inputs']['student_sha256'] and training['recipe'] == recipe
                if dpo_steps != 400:
                    prior_run = read(root / 'baselines400' / name / f'dpo_b{beta:g}_lr{lr:g}' / 'training.json')
                    assert training['endpoints'][0]['model_hash'] == prior_run['endpoints'][0]['model_hash']
                ep = training['endpoints'][-1]
                assert ep['step'] == dpo_steps
                adapted = load_diffusion(cfg, 'student', Path(ep['checkpoint']))
                assert fingerprint(adapted) == ep['model_hash']
                rows.append(dict(method='dpo', beta=beta, lr=lr, **plot_metrics(evaluator.model(adapted))))
        result = dict(seed=seed, dim=cfg['dim'], true_rank=cfg['rank'], train_pairs=len(data[0]),
                      eval_prompts=len(evaluator.c), eval_draws=cfg['eval_samples'], updates=400,
                      dpo_steps=dpo_steps, ot_inputs=ot['inputs'], dpo_source='verified historical' if seed<3 else 'new',
                      **hashes, rows=rows)
        save_json(path, result)
        log('baselines_complete', seed=seed)
        return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('root', type=Path)
    parser.add_argument('--seeds', nargs='+', type=int, default=list(range(5)))
    parser.add_argument('--dpo-steps', type=int, choices=[400, 4000], default=400)
    args = parser.parse_args()
    for seed in args.seeds:
        run(args.root.resolve(), seed, args.dpo_steps)
