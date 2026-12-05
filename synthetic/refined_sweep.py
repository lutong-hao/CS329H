"""Paired 400-step penalty sweep in five independent 64D worlds."""
import argparse
import fcntl
from pathlib import Path

import torch
from .adaptive import broad_world
from .benchmark import Evaluator, tensor_hash
from .efficiency import budget_anchors, fit_trajectory
from .focused import preference_pool, train_reward
from .highdim import MemoryBoundWorld, generator_readiness
from .models import Denoiser, Reward, freeze
from .reward_architecture import read
from .run import Log, draw_model, fingerprint, fit_diffusion, load_state, save_json
from .transport import fit_geometry
from .wide_mlp_followup import refine

WEIGHTS = [.01, .03, .1, .3, 1., 10.]
METHODS = ['preference', 'euclidean']


def load_diffusion(cfg, kind, path):
    m = Denoiser(cfg['dim'], cfg[kind + '_hidden'], cfg[kind + '_depth'])
    m.load_state_dict(load_state(path, 'cpu'))
    return freeze(m)


def new_models(world, cfg, protocol, out, log):
    (out / 'checkpoints').mkdir(exist_ok=True)
    teacher = fit_diffusion(world, cfg, 'teacher', out, log)
    student = fit_diffusion(world, cfg, 'student', out, log)
    save_json(out / 'generator_diagnostics.json', generator_readiness(
        world, {'teacher': teacher, 'student': student}, cfg, protocol))
    catalog, _ = preference_pool(world, cfg, 1)
    broad = broad_world(world, protocol['reward_contexts'], protocol['reward_item_noise'])
    pools, uniforms = preference_pool(broad, cfg, protocol['preference_pairs'])
    pools['val'], pools['test'] = catalog['val'], catalog['test']
    train_reward(world, dict(cfg, reward_hidden=1024, reward_steps=1600),
                 {'kind': 'mlp', 'pairs': protocol['preference_pairs']}, pools, uniforms, out / 'wide', log)
    reward_dir = out / 'refined'
    reward_dir.mkdir(exist_ok=True)
    if (reward_dir / 'metrics.json').exists():
        reward = Reward(cfg['dim'], 1024)
        reward.load_state_dict(load_state(reward_dir / 'reward.pt', 'cpu'))
        reward = freeze(reward)
    else:
        reward, stats = refine(cfg, pools, out / 'wide', reward_dir)
        save_json(reward_dir / 'metrics.json', stats)
    return teacher, student, reward


def sweep(seed, args):
    out = args.output / f'seed{seed}'
    out.mkdir(parents=True, exist_ok=True)
    lock = (out / 'run.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX)
    path = out / 'summary.json'
    if path.exists() and read(path).get('status') == 'complete':
        return
    log = Log(out)
    protocol = read(args.config)
    cfg = dict(protocol['base_config'], seed=seed)
    torch.set_num_threads(cfg['threads'])
    world = MemoryBoundWorld(cfg)
    historical = seed in (0, 1, 2)
    if historical:
        source = args.source / f'seed{seed}'
        assert cfg == read(source / 'protocol.json')['base_config']
        checkpoints = source / 'checkpoints'
        teacher = load_diffusion(cfg, 'teacher', checkpoints / 'teacher.pt')
        student = load_diffusion(cfg, 'student', checkpoints / 'student.pt')
        refined = args.refined / f'seed{seed}'
        reward = Reward(cfg['dim'], 1024)
        reward.load_state_dict(load_state(refined / 'reward.pt', 'cpu'))
        freeze(reward)
        hashes = read(source / 'summary.json')['frozen_hashes']
        assert hashes['teacher'] == fingerprint(teacher) and hashes['original'] == fingerprint(student)
    else:
        teacher, student, reward = new_models(world, cfg, protocol, out, log)
    c = world.contexts['train']

    @torch.no_grad()
    def draw(m, n, salt):
        gen = torch.Generator().manual_seed(seed + salt)
        noise = torch.randn(len(c), n, cfg['dim'], generator=gen)
        return draw_model(m, c, n, cfg, noise)

    bank = draw(teacher, 256, 3101)
    anchors = budget_anchors(bank, draw(student, cfg['anchors'] // 2, 3102))
    geo = fit_geometry(reward, anchors, c, cfg['dim'])
    vals = torch.tensor(geo['eigenvalues'])
    ratios = vals[:-1] / vals[1:].clamp_min(vals[0] * torch.finfo(vals.dtype).eps)
    k = int(ratios.argmax()) + 1
    geo = fit_geometry(reward, anchors, c, k)
    evaluator = Evaluator(world, student, teacher, cfg, geo['U'], cfg['eval_samples'], protocol['eval_projections'])
    inputs = dict(seed=seed, rank=k, updates=400, weights=WEIGHTS, teacher_bank_sha256=tensor_hash([bank]),
                  reward_sha256=fingerprint(reward), teacher_sha256=fingerprint(teacher), student_sha256=fingerprint(student))
    state = read(path) if path.exists() else dict(inputs=inputs, rows=[])
    assert state['inputs'] == inputs
    if historical:
        prev = read(refined / 'summary.json')
        assert k == prev['selected_rank']
        torch.testing.assert_close(vals, torch.tensor(prev['eigenvalues']))
        prior_path = args.euclidean / f'seed{seed}' / 'summary.json'
        control = read(prior_path) if prior_path.exists() else None
        if control:
            assert inputs['teacher_bank_sha256'] == control['teacher_bank_sha256']
            assert inputs['reward_sha256'] == control['reward_checkpoint_sha256']
    log('inputs_ready', seed=seed, selected_rank=k)
    for weight in WEIGHTS:
        for method in METHODS:
            if any(r['lambda'] == weight and r['method'] == method for r in state['rows']):
                continue
            if historical and weight == .1 and (method == 'preference' or control):
                metrics = prev['by_rank'][str(k)]['adaptation'] if method == 'preference' else control[method]
            else:
                trajectory = fit_trajectory(world, student, bank, geo, cfg, method, weight, [400],
                                            out / f'{method}_l{weight:g}', log)
                model = load_diffusion(cfg, 'student', trajectory['endpoints'][0]['checkpoint'])
                metrics = evaluator.model(model)
            state['rows'].append({'lambda': weight, 'method': method, 'metrics': metrics})
            save_json(path, state)
            log('evaluated', seed=seed, method=method, penalty=weight, reward=metrics['teacher_gap_closed'],
                style=metrics['normalized_preservation_error'])
    assert len(state['rows']) == len(WEIGHTS) * len(METHODS)
    save_json(path, dict(state, status='complete'))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for name in ['source', 'refined', 'euclidean', 'output', 'config']:
        p.add_argument('--' + name, type=Path, required=True)
    p.add_argument('--seeds', type=int, nargs='+', default=[0,3,1,4,2])
    args = p.parse_args()
    for seed in args.seeds:
        sweep(seed, args)
