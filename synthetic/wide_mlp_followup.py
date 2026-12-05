"""Fine-tune a wide reward MLP and compare fixed vs spectrum-selected OT rank."""
import argparse
import copy
from pathlib import Path

import torch
from torch.nn.functional import binary_cross_entropy_with_logits

from .adaptive import broad_world, gradient_quality
from .benchmark import Evaluator, tensor_hash
from .efficiency import budget_anchors, fit_trajectory
from .focused import preference_pool
from .highdim import MemoryBoundWorld
from .models import Denoiser, Reward, freeze
from .reward_architecture import read, geometry_error
from .run import Log, draw_model, fingerprint, load_state, reward_stats, save_json, checkpoint
from .transport import fit_geometry


def refine(cfg, pools, previous, out):
    model = Reward(cfg['dim'], 1024)
    model.load_state_dict(load_state(previous / 'reward.pt', 'cpu'))
    old = read(previous / 'metrics.json')
    best = reward_stats(model, pools['val'])['nll']
    assert abs(best - old['validation_clean']['nll']) < 1e-6
    best_state = copy.deepcopy(model.state_dict())
    selected, history = 0, [{'extra_updates': 0, 'validation_nll': best}]
    average = freeze(copy.deepcopy(model))
    optimizer = torch.optim.Adam(model.parameters(), lr=0.00015, weight_decay=1e-5)
    gen = torch.Generator().manual_seed(cfg['seed'] + 722)
    n = len(pools['train'][0])
    batch = (cfg['pretrain_batch'],)
    for _ in range(old['selected_step']):
        torch.randint(n, batch, generator=gen)
    for step in range(1, 801):
        ix = torch.randint(n, batch, generator=gen)
        c, a, b, y = [v[ix] for v in pools['train'][:4]]
        loss = binary_cross_entropy_with_logits(model(a, c) - model(b, c), y)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5)
        optimizer.step()
        with torch.no_grad():
            for avg, param in zip(average.parameters(), model.parameters()):
                avg.lerp_(param, .01)
        if step % 400 == 0:
            nll = reward_stats(average, pools['val'])['nll']
            history.append({'extra_updates': step, 'validation_nll': nll})
            if nll < best:
                best, selected = nll, step
                best_state = copy.deepcopy(average.state_dict())
    model.load_state_dict(best_state)
    checkpoint(out / 'reward.pt', best_state)
    return freeze(model), dict(initial_step=old['selected_step'], selected_extra_updates=selected,
                               history=history, test=reward_stats(model, pools['test']))


def run(src, previous, oracle, out):
    out.mkdir(exist_ok=True, parents=True)
    doc = read(src / 'protocol.json')
    cfg, protocol = doc['base_config'], doc['protocol']
    seed = cfg['seed']
    torch.set_num_threads(cfg['threads'])
    log = Log(out)
    world = MemoryBoundWorld(cfg)
    catalog, _ = preference_pool(world, cfg, 1)
    broad = broad_world(world, protocol['reward_contexts'], protocol['reward_item_noise'])
    pools, _ = preference_pool(broad, cfg, protocol['preference_pairs'])
    pools['val'], pools['test'] = catalog['val'], catalog['test']
    hashes = read(src / 'data.json')
    assert tensor_hash(pools['train'][:4]) == hashes['observed_train_sha256']
    assert tensor_hash(pools['val'][:4]) == hashes['validation_sha256']
    if (out / 'reward_metrics.json').exists():
        reward = Reward(cfg['dim'], 1024)
        reward.load_state_dict(load_state(out / 'reward.pt', 'cpu'))
        freeze(reward)
        metrics = read(out / 'reward_metrics.json')
    else:
        reward, metrics = refine(cfg, pools, previous / 'mlp1024', out)
        save_json(out / 'reward_metrics.json', metrics)
    log('reward_fit', seed=seed, extra=metrics['selected_extra_updates'], nll=metrics['test']['nll'])
    del pools, catalog
    prior = read(src / 'summary.json')

    def model(kind, path):
        m = Denoiser(cfg['dim'], cfg[kind + '_hidden'], cfg[kind + '_depth'])
        m.load_state_dict(load_state(path, 'cpu'))
        return freeze(m)

    teacher = model('teacher', src / 'checkpoints/teacher.pt')
    student = model('student', src / 'checkpoints/student.pt')
    assert fingerprint(teacher) == prior['frozen_hashes']['teacher']
    assert fingerprint(student) == prior['frozen_hashes']['original']

    @torch.no_grad()
    def draw(m, c, n, offset):
        noise = torch.randn(len(c), n, cfg['dim'], generator=torch.Generator().manual_seed(seed + offset))
        return draw_model(m, c, n, cfg, noise)

    c, vc = world.contexts['train'], world.contexts['val']
    audit_x = torch.cat([draw(teacher, vc, 256, 3103)[:, :16],
                         draw(student, vc, protocol['validation_samples'], 3104)[:, :16]], dim=1)
    audit = gradient_quality(world, reward, audit_x, vc, cfg['k'])
    bank = draw(teacher, c, 256, 3101)
    assert tensor_hash([bank]) == read(oracle / 'summary.json')['teacher_bank_sha256']
    anchors = budget_anchors(bank, draw(student, c, cfg['anchors'] // 2, 3102))
    fixed = fit_geometry(reward, anchors, c, cfg['k'])
    # The global eigenvalues use all 64 coordinates and are independent of the retained rank.
    eigenvalues = torch.tensor(fixed['eigenvalues'])
    ratios = eigenvalues[:-1] / eigenvalues[1:].clamp_min(torch.finfo(eigenvalues.dtype).eps * eigenvalues[0])
    selected = int(ratios.argmax()) + 1
    state = dict(seed=seed, reward=metrics, gradient=audit, selected_rank=selected,
                 eigenvalues=eigenvalues.tolist(), largest_ratio=float(ratios.max()), by_rank={})
    save_json(out / 'summary.json', state)
    log('geometry', seed=seed, selected_rank=selected, cosine=audit['gradient_cosine'])
    evaluator = Evaluator(world, student, teacher, cfg, fixed['U'], cfg['eval_samples'], protocol['eval_projections'])
    for k in dict.fromkeys([cfg['k'], selected]):
        geo = fixed if k == cfg['k'] else fit_geometry(reward, anchors, c, k)
        tr = fit_trajectory(world, student, bank, geo, cfg, 'preference', .1, [400], out / f'ot_k{k}', log)
        evaluator.u = geo['U']
        measured = evaluator.model(model('student', tr['endpoints'][0]['checkpoint']))
        state['by_rank'][k] = dict(geometry=geometry_error(world, geo), adaptation=measured)
        save_json(out / 'summary.json', state)
        log('endpoint', seed=seed, rank=k, reward=measured['teacher_gap_closed'],
            style=measured['normalized_preservation_error'])
    save_json(out / 'summary.json', dict(state, status='complete'))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ['source', 'previous', 'oracle', 'output']:
        parser.add_argument('--' + name, type=Path, required=True)
    args = parser.parse_args()
    for seed in range(3):
        folder = f'seed{seed}'
        result = args.output / folder / 'summary.json'
        if not (result.exists() and read(result).get('status') == 'complete'):
            run(args.source / folder, args.previous / folder, args.oracle / folder, result.parent)
