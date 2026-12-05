"""DPO on the exact archived style-count ablation inputs, executed remotely.

The native DPO loss and resumable optimizer loop are reused without changes.
Reward corruption changes neither DPO's labels nor its reference model.
"""
import argparse
import concurrent.futures
import hashlib
import json
import multiprocessing
import os
from pathlib import Path
import time

import torch

from .adaptive import broad_world
from .benchmark import Evaluator, tensor_hash
from .dpo import draw_corruption, preference_logits
from .efficiency import ValidationEvaluator
from .focused import preference_pool
from .highdim import MemoryBoundWorld
from .models import Reward, freeze
from .overnight import Seed, path_name, train_to
from .overnight_inputs import models as legacy_models
from .refined_sweep import load_diffusion
from .run import fingerprint, load_state, save_json


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class ArchivedSeed(Seed):
    def __init__(self, archive, legacy, styles, seed, out, threads):
        directory = archive / f'styles{styles}_rank8' / f'seed{seed}'
        cfg = read(directory / 'config.json')
        assert cfg['seed'] == seed and cfg['dim'] == 64 and cfg['rank'] == 8
        assert len(cfg['student_style']) == styles
        self.seed, self.cfg = seed, cfg
        # Match the archived data-generation arithmetic before reducing threads
        # for the independent adaptation jobs.
        torch.set_num_threads(cfg['threads'])
        self.world = MemoryBoundWorld(cfg)
        original_inputs = read(directory / 'inputs.json')
        frozen = load_state(legacy / 'frozen' / f'seed{seed}.pt', 'cpu')
        # All four style worlds at rank eight share the same rotation, content
        # catalog and contexts. Reuse their archived bit patterns instead of
        # recomputing QR/matrix products on a potentially different CPU.
        for key in ['Q', 'U', 'V', 'A', 'eigenvalues', 'content']:
            torch.testing.assert_close(getattr(self.world,key),frozen['world'][key],rtol=1e-5,atol=1e-6)
            setattr(self.world,key,frozen['world'][key])
        for split in self.world.contexts:
            assert torch.equal(self.world.contexts[split],frozen['world']['contexts'][split])
        if styles != 3:
            angles = torch.arange(styles)*(2*torch.pi/styles)
            prototypes = torch.stack([angles.cos(),angles.sin()],dim=1)*cfg['style_radius']
            self.world.styles = prototypes @ self.world.Q[:,cfg['rank']:cfg['rank']+2].T
        if styles == 3:
            vars(self.world).update(frozen['world'])
            teacher, self.original, self.reward = legacy_models(legacy, seed, cfg)
            pairs, val_pairs = frozen['pairs'], frozen['val_pairs']
            assert tensor_hash(pairs) == frozen['observed_train_sha256']
            assert tensor_hash(val_pairs) == frozen['validation_sha256']
        else:
            teacher = load_diffusion(cfg, 'teacher', directory / 'checkpoints/teacher.pt')
            self.original = load_diffusion(cfg, 'student', directory / 'checkpoints/student.pt')
            self.reward = Reward(cfg['dim'], cfg['reward_hidden'])
            self.reward.load_state_dict(load_state(directory / 'reward/reward.pt', 'cpu'))
            freeze(self.reward)
            plan = read(archive / 'protocol.json')['plan']
            catalog, _ = preference_pool(self.world, cfg, 1)
            broad = broad_world(self.world, plan['reward_contexts'], plan['reward_item_noise'])
            pools, _ = preference_pool(broad, cfg, plan['preference_pairs'])
            pairs, val_pairs = pools['train'][:4], catalog['val'][:4]
            expected = read(directory / 'reward/data.json')
            assert tensor_hash(pairs) == expected['training_pairs_sha256'], 'Training data differs from OT reward fitting'
            assert tensor_hash(val_pairs) == expected['validation_sha256']
        assert len(pairs[3]) == 200000
        for name, model in [('teacher', teacher), ('student', self.original), ('reward', self.reward)]:
            assert fingerprint(model) == original_inputs[name], name
        data = load_state(directory / 'references.pt', 'cpu')
        geo = load_state(directory / 'conditions/learned/geometry.pt', 'cpu')
        if styles == 3:
            for key in ['noise', 'original', 'teacher', 'teacher_fresh', 'original_fresh']:
                assert torch.equal(data['test'][key], frozen['test'][key]), key
        self.data = dict(data, pairs=pairs, val_pairs=val_pairs, geometry=geo)
        self.test = Evaluator(self.world, self.original, teacher, cfg, geo['U'],
                              cfg['eval_samples'], 128, reference_bank=data['test'])
        self.val = ValidationEvaluator(self.world.contexts['val'], data['val_original'],
                    data['val_teacher'], data['val_noise'], cfg, geo['U'], 128, self.reward)
        audit = dict(styles=styles, seed=seed, training_pairs=len(pairs[3]),
                     training_sha256=tensor_hash(pairs), validation_sha256=tensor_hash(val_pairs),
                     references_sha256=sha(directory / 'references.pt'),
                     original_model_hashes=original_inputs,
                     test_noise_sha256=tensor_hash([self.test.noise]),
                     test_prompt_count=len(self.test.c), samples_per_prompt=self.test.n,
                     original_test_metrics=self.test.measure(self.test.original),
                     generator_readiness=read(directory / 'readiness.json'),
                     shared_world_factors='Exact archived rank-8 rotation/content/context tensors reused across style counts',
                     same_observed_pairs_as_original_reward_fit=True,
                     mkl_cbwr=os.environ.get("MKL_CBWR"),
                     torch_version=torch.__version__,
                     no_reward_or_geometry_in_dpo_training=True)
        out.mkdir(parents=True, exist_ok=True)
        if (out / 'input-audit.json').exists():
            assert read(out / 'input-audit.json') == audit
        else:
            save_json(out / 'input-audit.json', audit)
        torch.set_num_threads(threads)


def one_world(task):
    archive, legacy, out, plan, styles, seed, preflight = task
    directory = Path(out) / f'styles{styles}_rank8' / f'seed{seed}'
    started = time.monotonic()
    s = ArchivedSeed(Path(archive), Path(legacy), styles, seed, directory,
                     plan['threads_per_worker'])
    reference_hash = fingerprint(s.original)
    if preflight:
        c, a, b, _ = [v[:8] for v in s.data['pairs']]
        t, noise = draw_corruption(8, 64, torch.Generator().manual_seed(329))
        initial, _, _ = preference_logits(s.original, s.original, c, a, b, t, noise, 10)
        assert torch.equal(initial, torch.zeros_like(initial))
        # Replay a real archived endpoint through the reused training loop.
        spec = dict(method='dpo', lr=.0003, beta=10)
        dest = directory / 'runs' / path_name(spec)
        dest.mkdir(parents=True, exist_ok=True)
        train_to(s, spec, [400], dest)
        row = read(dest / 'step400/metrics.json')
        old = Path(legacy) / 'results' / f'seed{seed}' / path_name(spec) / 'step400/metrics.json'
        audit = dict(initial_reference_logits_zero=True, reference_frozen=fingerprint(s.original)==reference_hash)
        if styles == 3 and old.exists():
            prior = read(old)
            fields = ['normalized_preservation_error', 'teacher_gap_closed']
            audit['legacy_endpoint_absolute_differences'] = {k:abs(row['test'][k]-prior['test'][k]) for k in fields}
            assert max(audit['legacy_endpoint_absolute_differences'].values()) < .005, audit
        save_json(directory / 'preflight.json', audit)
        return dict(styles=styles, seed=seed, preflight=audit)
    for lr in plan['learning_rates']:
        for beta in plan['betas']:
            spec = dict(method='dpo', lr=lr, beta=beta)
            dest = directory / 'runs' / path_name(spec)
            dest.mkdir(parents=True, exist_ok=True)
            train_to(s, spec, plan['steps'], dest)
            assert fingerprint(s.original) == reference_hash
    result = dict(styles=styles, seed=seed, seconds=time.monotonic()-started, status='completed')
    save_json(directory / 'status.json', result)
    return result


def summarize(out, plan):
    rows = []
    for path in sorted(out.glob('styles*_rank8/seed*/runs/*/step*/metrics.json')):
        row = read(path)
        row['world'] = path.relative_to(out).parts[0]
        row['source'] = str(path.relative_to(out))
        rows.append(row)
    expected = len(plan['styles'])*len(plan['seeds'])*len(plan['betas'])*len(plan['learning_rates'])*len(plan['steps'])
    result = dict(status='completed' if len(rows)==expected else 'running',
                  expected_endpoints=expected, completed_endpoints=len(rows), rows=rows)
    save_json(out / 'metrics.json', result)
    return result


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--archive', type=Path, required=True)
    p.add_argument('--legacy', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--config', type=Path, required=True)
    p.add_argument('--preflight', action='store_true')
    a = p.parse_args()
    plan = read(a.config)
    a.out.mkdir(parents=True, exist_ok=True)
    if (a.out / 'protocol.json').exists():
        assert read(a.out / 'protocol.json') == plan
    else:
        save_json(a.out / 'protocol.json', plan)
    save_json(a.out / 'source-sha256.json', {p.name:sha(p) for p in Path(__file__).parent.glob('*.py')})
    if a.preflight:
        for styles in [3, 8]:
            result = one_world((a.archive, a.legacy, a.out, plan, styles, 0, True))
            print(json.dumps(result), flush=True)
        # Verify every world/seed before launching expensive parallel fitting.
        for styles in plan['styles']:
            for seed in plan['seeds']:
                if styles in [3,8] and seed==0:
                    continue
                directory=a.out/f'styles{styles}_rank8'/f'seed{seed}'
                verified=ArchivedSeed(a.archive,a.legacy,styles,seed,directory,
                                      plan['threads_per_worker'])
                del verified
                print('INPUT HASHES VERIFIED',styles,seed,flush=True)
        return
    tasks = [(a.archive,a.legacy,a.out,plan,styles,seed,False)
             for styles in plan['styles'] for seed in plan['seeds']]
    with concurrent.futures.ProcessPoolExecutor(max_workers=plan['workers'],
            mp_context=multiprocessing.get_context('spawn')) as pool:
        futures = [pool.submit(one_world, t) for t in tasks]
        for future in concurrent.futures.as_completed(futures):
            print(json.dumps(future.result()), flush=True)
            state = summarize(a.out, plan)
            print('PROGRESS', state['completed_endpoints'], '/', state['expected_endpoints'], flush=True)
    state = summarize(a.out, plan)
    assert state['status']=='completed'
    print('DPO ABLATIONS COMPLETE', state['completed_endpoints'], flush=True)


if __name__ == '__main__':
    main()
