"""Paired 64D reward-architecture comparison on saved diffusion runs."""
import argparse
import json
from pathlib import Path

import torch

from .adaptive import broad_world, gradient_quality
from .benchmark import Evaluator, tensor_hash
from .efficiency import budget_anchors, fit_trajectory
from .focused import preference_pool, train_reward
from .highdim import MemoryBoundWorld
from .models import Denoiser, freeze
from .run import Log, draw_model, fingerprint, load_state, save_json
from .transport import fit_geometry


def read(path):
    return json.loads(path.read_text())


def geometry_error(world, geo):
    # This score uses the synthetic oracle only after the geometry is fitted.
    gradients = world.contexts['train'] @ world.A
    truth = gradients.unsqueeze(2) * gradients.unsqueeze(1)
    basis = geo['U']
    fitted = basis @ geo['Hc'] @ basis.T
    return {'subspace_overlap': ((basis.T @ world.U).square().sum() / basis.shape[1]).item(),
            'relative_conditional_frobenius': ((fitted - truth).norm() / truth.norm()).item()}


def run(src, oracle, out):
    out.mkdir(parents=True, exist_ok=True)
    log = Log(out)
    doc = read(src / 'protocol.json')
    cfg, protocol = doc['base_config'], doc['protocol']
    seed = cfg['seed']
    torch.set_num_threads(cfg['threads'])
    world = MemoryBoundWorld(cfg)
    prior = read(src / 'summary.json')
    control = next(r['metrics'] for r in prior['results'] if r['family'] == 'preference'
                   and r['step'] == 400 and r['teacher_samples'] == 256 and r['lambda'] == .1)
    previous = read(src / 'reward_quality.json')
    baseline = previous['comparison_metrics']
    # Historical validation selection agrees with using just the first two looks.
    assert min(baseline['history'][:2], key=lambda row: row['validation_nll'])['step'] == baseline['selected_step']
    rows = {'mlp512': {'comparison': baseline, 'gradient': previous['generated_validation_gradients'],
                       'adaptation': control,
                       'geometry': geometry_error(world, load_state(src / 'teacher_256/geometry.pt', 'cpu'))}}
    state = {'seed': seed, 'model_results': rows, 'reward_update_limit': 1600,
             'validation_steps': [800, 1600], 'ot_updates': 400, 'lambda': .1, 'teacher_samples': 256}
    save_json(out / 'summary.json', state)

    def denoiser(kind, path):
        model = Denoiser(cfg['dim'], cfg[kind + '_hidden'], cfg[kind + '_depth'])
        model.load_state_dict(load_state(path, 'cpu'))
        return freeze(model)

    original = denoiser('student', src / 'checkpoints/student.pt')
    teacher = denoiser('teacher', src / 'checkpoints/teacher.pt')
    assert fingerprint(original) == prior['frozen_hashes']['original']
    assert fingerprint(teacher) == prior['frozen_hashes']['teacher']
    catalog, _ = preference_pool(world, cfg, 1)
    wider = broad_world(world, protocol['reward_contexts'], protocol['reward_item_noise'])
    pairs = protocol['preference_pairs']
    pools, uniforms = preference_pool(wider, cfg, pairs)
    pools['val'], pools['test'] = catalog['val'], catalog['test']
    hashes = read(src / 'data.json')
    assert tensor_hash(pools['train'][:4]) == hashes['observed_train_sha256']
    assert tensor_hash(pools['val'][:4]) == hashes['validation_sha256']
    log('verified_inputs', seed=seed, pairs=pairs)

    @torch.no_grad()
    def draw(model, contexts, n, offset):
        noise = torch.randn(len(contexts), n, cfg['dim'], generator=torch.Generator().manual_seed(seed + offset))
        return draw_model(model, contexts, n, cfg, noise)

    c, vc = world.contexts['train'], world.contexts['val']
    vt = draw(teacher, vc, 256, 3103)
    vs = draw(original, vc, protocol['validation_samples'], 3104)
    audit_samples = torch.cat([vt[:, :16], vs[:, :16]], dim=1)
    models = {}
    for name, kind in [('bilinear', 'bilinear'), ('mlp1024', 'mlp'), ('rank8', 'low_rank_bilinear')]:
        model, metrics = train_reward(world, dict(cfg, reward_hidden=1024, reward_steps=1600),
                                      {'kind': kind, 'pairs': pairs, 'rank': cfg['k']},
                                      pools, uniforms, out / name, log)
        models[name] = model
        rows[name] = {'comparison': metrics, 'gradient': gradient_quality(world, model, audit_samples, vc, cfg['k'])}
        save_json(out / 'summary.json', state)
        log('gradient_audit', model=name, cosine=rows[name]['gradient']['gradient_cosine'])
    del pools, uniforms
    bank = draw(teacher, c, 256, 3101)
    assert tensor_hash([bank]) == read(oracle / 'summary.json')['teacher_bank_sha256']
    anchors = budget_anchors(bank, draw(original, c, cfg['anchors'] // 2, 3102))
    evaluator = Evaluator(world, original, teacher, cfg, world.U, cfg['eval_samples'], protocol['eval_projections'])
    for name, model in models.items():
        geo = fit_geometry(model, anchors, c, cfg['k'])
        rows[name]['geometry'] = geometry_error(world, geo)
        trajectory = fit_trajectory(world, original, bank, geo, cfg, 'preference', .1, [400], out / name / 'ot', log)
        endpoint = denoiser('student', trajectory['endpoints'][0]['checkpoint'])
        # Only this auxiliary diagnostic depends on the reward model's learned basis.
        evaluator.u = geo['U']
        result = evaluator.model(endpoint)
        rows[name]['adaptation'] = result
        save_json(out / 'summary.json', state)
        log('adaptation_evaluated', model=name, reward=result['teacher_gap_closed'],
            style=result['normalized_preservation_error'])
    save_json(out / 'summary.json', dict(state, status='complete'))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ['source', 'oracle', 'output']:
        parser.add_argument('--' + arg, type=Path, required=True)
    args = parser.parse_args()
    for seed in range(3):
        folder = f'seed{seed}'
        run(args.source / folder, args.oracle / folder, args.output / folder)
