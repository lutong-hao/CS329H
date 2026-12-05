"""Complete the matched 3x2 OT-metric / preservation-penalty ablation."""
import argparse
import copy
import csv
import fcntl
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev
import time

import torch

from .additional_baselines import BaselineSeed, isotropic_geometry
from .models import sample
from .overnight import Seed, log, path_name, train_to
from .run import save_json
from .supplement import completed


class AblationSeed(BaselineSeed):
    def loss(self, model, spec):
        cfg = self.cfg
        ctx, bank = self.world.contexts['train'], self.data['bank']
        ids = torch.randint(len(ctx), (cfg['prompts_per_step'],), device=ctx.device)
        c = ctx[ids]
        noise = torch.randn(len(c), cfg['samples_per_prompt'], cfg['dim'], device=c.device)
        bi = torch.randint(bank.shape[1], (len(c), cfg['samples_per_prompt']), device=c.device)
        with torch.no_grad():
            reference = sample(self.original, c, noise, cfg['sample_steps'])
        generated = sample(model, c, noise, cfg['sample_steps'])
        if spec['method'] == 'preference_full':
            geometry = self.data['geometry']
        elif spec['method'] == 'projected_isotropic_full':
            if not hasattr(self, '_isotropic'):
                self._isotropic = isotropic_geometry(self.data['geometry'])
            geometry = self._isotropic
        else:
            raise ValueError(spec['method'])
        alignment = self.transport(generated, bank[ids[:, None], bi], geometry, ids)
        regularizer = (generated-reference).square().sum(-1).mean()
        return alignment + spec['lambda'] * regularizer, [alignment.item(), regularizer.item()]


def verify(root):
    s = AblationSeed(root, 0)
    model = copy.deepcopy(s.original).requires_grad_(True).train()
    with torch.no_grad():
        next(model.parameters()).add_(.001)
    result = {}
    for new, old, loss_fn in [('preference_full', 'preference', Seed.loss),
                              ('projected_isotropic_full', 'projected_isotropic', BaselineSeed.loss)]:
        for lam in [0., .1]:
            torch.manual_seed(1234)
            actual, parts = s.loss(model, dict(method=new, lr=.0003, **{'lambda': lam}))
            ga = torch.autograd.grad(actual, tuple(model.parameters()))
            rng_actual = torch.get_rng_state()
            # Independently reconstruct the desired loss from the existing
            # alignment implementation and a replayed full-space penalty.
            torch.manual_seed(1234)
            alignment, _ = loss_fn(s, model, dict(method=old, lr=.0003, **{'lambda': 0.}))
            rng_old = torch.get_rng_state()
            torch.manual_seed(1234)
            ctx, cfg = s.world.contexts['train'], s.cfg
            ids = torch.randint(len(ctx), (cfg['prompts_per_step'],), device=ctx.device)
            c = ctx[ids]
            noise = torch.randn(len(c), cfg['samples_per_prompt'], cfg['dim'], device=c.device)
            with torch.no_grad():
                reference = sample(s.original, c, noise, cfg['sample_steps'])
            generated = sample(model, c, noise, cfg['sample_steps'])
            reg = (generated-reference).square().sum(-1).mean()
            expected = alignment + lam * reg
            gb = torch.autograd.grad(expected, tuple(model.parameters()))
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
            # Two separate sampling graphs may differ at floating point summation precision.
            for a, b in zip(ga, gb):
                torch.testing.assert_close(a, b, rtol=0 if lam == 0 else 1e-5,
                                           atol=0 if lam == 0 else 1e-6)
            assert torch.equal(rng_actual, rng_old)
            assert parts[1] == reg.item()
            result[f'{new}_lambda{lam:g}'] = 'loss, gradients, full penalty, and paired RNG verified'
    return result


def summarize(root, out, plan, rows):
    # Use exactly the common 12-lambda grid for all six cells.
    previous = []
    for rel in ['supplements/dense64-20261118/metrics.json',
                'supplements/additional-baselines-20261118/baseline-metrics.json']:
        previous.extend(json.loads((root/rel).read_text()))
    methods = ['preference', 'euclidean', 'projected_isotropic', 'euclidean_full'] + plan['methods']
    combined = [r for r in previous + rows if r['spec']['method'] in methods
                and r['spec']['lr'] == plan['lr'] and r['step'] == 400
                and r['spec']['lambda'] in plan['lambdas']]
    save_json(out/'six-cell-metrics.json', combined)
    groups = defaultdict(dict)
    for r in combined:
        key = r['spec']['method'], r['spec']['lambda']
        assert r['seed'] not in groups[key]
        groups[key][r['seed']] = r
    means, incomplete = [], []
    for (method, lam), seeds in sorted(groups.items()):
        if set(seeds) != set(plan['seeds']):
            incomplete.append(dict(method=method, **{'lambda': lam}, seeds=sorted(seeds)))
            continue
        row = dict(method=method, **{'lambda': lam}, lr=plan['lr'], step=400, n_seeds=len(seeds))
        for key in ['teacher_gap_closed', 'normalized_preservation_error', 'normalized_teacher_error',
                    'content_variance_ratio_to_teacher', 'content_distance_to_catalog']:
            values = [seeds[i]['test'][key] for i in plan['seeds']]
            row[key], row[key+'_sd'] = mean(values), stdev(values)
        means.append(row)
    save_json(out/'paired-means.json', means)
    save_json(out/'incomplete-settings.json', incomplete)
    with (out/'paired-means.csv').open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(means[0]))
        w.writeheader()
        w.writerows(means)
    # Selection uses validation only, not test-grid maxima. A validation cap
    # does not guarantee that the true test style error will meet that cap.
    selected = []
    for method in methods:
        for seed in plan['seeds']:
            candidates = [r for r in combined if r['seed']==seed and r['spec']['method']==method]
            for cap in plan['validation_style_caps']:
                eligible = [r for r in candidates if r['validation']['preservation_error'] <= cap]
                chosen = max(eligible, key=lambda r:(r['validation']['learned_utility'], -r['spec']['lambda'])) if eligible else None
                selected.append(dict(method=method, seed=seed, validation_style_cap=cap,
                                     feasible=bool(eligible), selected=chosen))
    save_json(out/'validation-selected.json', selected)


def main(root, config):
    plan = json.loads(config.read_text())
    prior = json.loads((root/'configs/additional_baselines64.json').read_text())
    assert plan['lambdas'] == prior['lambdas'] and plan['seeds'] == prior['seeds']
    assert plan['lr'] == prior['lr'] == .0003
    out = root/'supplements'/plan['name']
    out.mkdir(parents=True, exist_ok=True)
    if (out/'protocol.json').exists():
        assert json.loads((out/'protocol.json').read_text()) == plan
    else:
        save_json(out/'protocol.json', plan)
    with (out/'run.lock').open('a') as own, (root/'results/campaign.lock').open('a') as shared:
        fcntl.flock(own, fcntl.LOCK_EX | fcntl.LOCK_NB)
        fcntl.flock(shared, fcntl.LOCK_EX)
        assert json.loads((root/'supplements/additional-baselines-20261118/status.json').read_text())['status']=='finished'
        if not (out/'verification.json').exists():
            save_json(out/'status.json', dict(status='verifying'))
            save_json(out/'verification.json', verify(root))
        rows, sources, failures, seeds = [], [], [], {}
        tasks = [(seed, dict(method=method, lr=plan['lr'], **{'lambda': lam}))
                 for lam in plan['lambdas'] for method in plan['methods'] for seed in plan['seeds']]
        started = time.time()
        for index, (seed, spec) in enumerate(tasks):
            save_json(out/'status.json', dict(status='running', attempted=index, completed=len(rows),
                      total=len(tasks), failures=len(failures), seed=seed, spec=spec, started=started))
            dest = out/'results'/f'seed{seed}'/path_name(spec)
            if (dest/'failed.json').exists():
                failures.append(json.loads((dest/'failed.json').read_text()))
                continue
            source = dest/'step400'
            row = completed(source, seed, spec, 400)
            if row is None and spec['lambda'] == 0:
                old_method = 'preference' if spec['method']=='preference_full' else 'projected_isotropic'
                old = dict(spec, method=old_method)
                source_root = root/'results' if old_method=='preference' else root/'supplements/additional-baselines-20261118/results'
                source = source_root/f'seed{seed}'/path_name(old)/'step400'
                for marker in plan['checkpoints']:
                    assert completed(source.parent/f'step{marker}', seed, old, marker) is not None
                previous = completed(source, seed, old, 400)
                row = dict(previous, spec=spec, reused_equivalent_spec=old)
            if row is None:
                if seed not in seeds:
                    seeds[seed] = AblationSeed(root, seed)
                dest.mkdir(parents=True, exist_ok=True)
                try:
                    train_to(seeds[seed], spec, plan['checkpoints'], dest)
                except FloatingPointError as error:
                    failure = dict(seed=seed, spec=spec, reason=str(error))
                    save_json(dest/'failed.json', failure)
                    failures.append(failure)
                    log('ablation_numerical_failure', **failure)
                    continue
                source = dest/'step400'
                row = completed(source, seed, spec, 400)
                assert row is not None
            rows.append(row)
            sources.append(dict(seed=seed, spec=spec, source=str(source.relative_to(root)),
                                checkpoints=plan['checkpoints'], reused_equivalent_spec=row.get('reused_equivalent_spec')))
            save_json(out/'metrics.json', rows)
            save_json(out/'sources.json', sources)
            log('ablation_result', completed=len(rows), attempted=index+1, total=len(tasks), seed=seed, spec=spec)
        summarize(root, out, plan, rows)
        save_json(out/'status.json', dict(status='finished', completed=len(rows), total=len(tasks),
                  numerical_failures=failures, started=started, finished=time.time()))
        log('ablation_finished', completed=len(rows), total=len(tasks), numerical_failures=failures)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('root', type=Path)
    p.add_argument('config', type=Path)
    a = p.parse_args()
    main(a.root.resolve(), a.config)
