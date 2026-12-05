"""Swap the OT ground cost on the matched, refined wide-MLP experiment."""
import argparse
import math
from pathlib import Path

import torch

from .benchmark import Evaluator, tensor_hash
from .efficiency import budget_anchors, fit_trajectory
from .highdim import MemoryBoundWorld
from .models import Denoiser, Reward, freeze
from .reward_architecture import read
from .run import Log, draw_model, fingerprint, load_state, save_json
from .transport import fit_geometry


def run(source, refined, oracle, output):
    output.mkdir(parents=True, exist_ok=True)
    doc = read(source / 'protocol.json')
    cfg = doc['base_config']
    seed = cfg['seed']
    torch.set_num_threads(cfg['threads'])
    log = Log(output)
    world = MemoryBoundWorld(cfg)
    original_hashes = read(source / 'summary.json')['frozen_hashes']
    prior = read(refined / 'summary.json')
    assert prior['status'] == 'complete' and seed == prior['seed']
    k = prior['selected_rank']

    def denoiser(kind, path):
        m = Denoiser(cfg['dim'], cfg[kind + '_hidden'], cfg[kind + '_depth'])
        m.load_state_dict(load_state(path, 'cpu'))
        return freeze(m)

    teacher = denoiser('teacher', source / 'checkpoints/teacher.pt')
    student = denoiser('student', source / 'checkpoints/student.pt')
    assert fingerprint(teacher) == original_hashes['teacher']
    assert fingerprint(student) == original_hashes['original']
    reward = Reward(cfg['dim'], 1024)
    reward.load_state_dict(load_state(refined / 'reward.pt', 'cpu'))
    freeze(reward)
    prompts = world.contexts['train']

    @torch.no_grad()
    def draw(model, n, offset):
        g = torch.Generator().manual_seed(seed + offset)
        noise = torch.randn(len(prompts), n, cfg['dim'], generator=g)
        return draw_model(model, prompts, n, cfg, noise)

    bank = draw(teacher, 256, 3101)
    bank_hash = tensor_hash([bank])
    assert bank_hash == read(oracle / 'summary.json')['teacher_bank_sha256']
    anchors = budget_anchors(bank, draw(student, cfg['anchors'] // 2, 3102))
    geo = fit_geometry(reward, anchors, prompts, k)
    torch.testing.assert_close(torch.tensor(geo['eigenvalues']), torch.tensor(prior['eigenvalues']))
    log('paired_inputs', seed=seed, rank=k)
    tr = fit_trajectory(world, student, bank, geo, cfg, 'euclidean', .1, [400], output / 'ot', log)
    ev = Evaluator(world, student, teacher, cfg, geo['U'], cfg['eval_samples'], doc['protocol']['eval_projections'])
    pref_model = denoiser('student', refined / f'ot_k{k}/checkpoints/preference_l0.1.pt')
    preference = ev.model(pref_model)
    for key in ['teacher_gap_closed', 'normalized_preservation_error']:
        assert math.isclose(preference[key], prior['by_rank'][str(k)]['adaptation'][key], abs_tol=1e-6)
    euclidean = ev.model(denoiser('student', tr['endpoints'][0]['checkpoint']))
    result = dict(seed=seed, rank=k, penalty=.1, updates=400, teacher_bank_sha256=bank_hash,
                  reward_checkpoint_sha256=fingerprint(reward), original_utility=ev.original_stats['true_utility'],
                  teacher_utility=ev.teacher_stats['true_utility'], style_denominator=ev.preservation_denominator,
                  preference=preference, euclidean=euclidean)
    save_json(output / 'summary.json', result)
    log('evaluated', seed=seed, reward=euclidean['teacher_gap_closed'], style=euclidean['normalized_preservation_error'])


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for key in ['source', 'refined', 'oracle', 'output']:
        p.add_argument('--' + key, type=Path, required=True)
    args = p.parse_args()
    for seed in range(3):
        paths = [getattr(args, key) / f'seed{seed}' for key in ['source', 'refined', 'oracle', 'output']]
        if not (paths[-1] / 'summary.json').exists():
            run(*paths)
