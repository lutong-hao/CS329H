"""Freeze each matched world's training and evaluation inputs for offline replay."""
import argparse
from pathlib import Path

import torch

from .adaptive import broad_world
from .benchmark import Evaluator, tensor_hash
from .efficiency import budget_anchors
from .focused import preference_pool
from .highdim import MemoryBoundWorld
from .models import Reward, freeze
from .refined_sweep import load_diffusion
from .reward_architecture import read
from .run import checkpoint, draw_model, fingerprint, load_state
from .transport import fit_geometry


def models(root, seed, cfg):
    folder = root / ('source' if seed < 3 else 'run') / f'seed{seed}'
    teacher, student = [load_diffusion(cfg, k, folder / 'checkpoints' / f'{k}.pt') for k in ('teacher', 'student')]
    reward_dir = root / 'refined' / f'seed{seed}' if seed < 3 else folder / 'refined'
    reward = Reward(cfg['dim'], 1024)
    reward.load_state_dict(load_state(reward_dir / 'reward.pt', 'cpu'))
    return teacher, student, freeze(reward)


def prepare(root, destination, seed):
    protocol = read(root / 'configs/cloud_64d_continue.json')
    cfg = dict(protocol['base_config'], seed=seed)
    torch.set_num_threads(cfg['threads'])
    world = MemoryBoundWorld(cfg)
    teacher, student, reward = models(root, seed, cfg)
    expected = read(root / 'run' / f'seed{seed}' / 'summary.json')['inputs']
    for name, model in [('teacher',teacher),('student',student),('reward',reward)]:
        assert fingerprint(model) == expected[name + '_sha256']
    def draw(model, contexts, n, salt):
        noise = torch.randn(len(contexts), n, cfg['dim'], generator=torch.Generator().manual_seed(seed + salt))
        with torch.no_grad():
            return noise, draw_model(model, contexts, n, cfg, noise)
    train = world.contexts['train']
    _, bank = draw(teacher, train, 256, 3101)
    assert tensor_hash([bank]) == expected['teacher_bank_sha256']
    _, anchors = draw(student, train, cfg['anchors']//2, 3102)
    geometry = fit_geometry(reward, budget_anchors(bank, anchors), train, expected['rank'])
    catalog, _ = preference_pool(world, cfg, 1)
    broad = broad_world(world, protocol['reward_contexts'], protocol['reward_item_noise'])
    pools, _ = preference_pool(broad, cfg, protocol['preference_pairs'])
    data, val_pairs = pools['train'][:4], catalog['val'][:4]
    validation = world.contexts['val']
    val_noise, val_original = draw(student, validation, 64, 3104)
    _, val_teacher = draw(teacher, validation, 64, 3103)
    ev = Evaluator(world,student,teacher,cfg,geometry['U'],cfg['eval_samples'],protocol['eval_projections'])
    result = dict(cfg=cfg, inputs=expected, world=vars(world), bank=bank, geometry=geometry,
                  pairs=data, val_pairs=val_pairs, observed_train_sha256=tensor_hash(data),
                  validation_sha256=tensor_hash(val_pairs), val_noise=val_noise, val_teacher=val_teacher,
                  val_original=val_original, test={k:getattr(ev,k) for k in
                      ['noise','original','teacher','teacher_fresh','original_fresh']})
    destination.mkdir(parents=True,exist_ok=True)
    checkpoint(destination / f'seed{seed}.pt', result)
    print('saved',seed,result['observed_train_sha256'],flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('root',type=Path)
    p.add_argument('out',type=Path)
    p.add_argument('--seeds',type=int,nargs='+',default=[0,1,2,3])
    a=p.parse_args()
    for s in a.seeds:
        prepare(a.root,a.out,s)
