"""Matched baselines that isolate the projector, metric weighting, and OT objective."""
import argparse
import copy
import fcntl
import json
from pathlib import Path
import time

import torch

from .models import sample
from .overnight import Seed, log, path_name, train_to
from .run import ot_batch_loss, save_json
from .supplement import completed
from .transport import preservation


def isotropic_geometry(geometry):
    k = geometry['U'].shape[1]
    h = geometry['Hc']
    scale = h.diagonal(dim1=-2, dim2=-1).mean(-1).clamp_min(0).sqrt()
    root = scale[:, None, None] * torch.eye(k, dtype=h.dtype, device=h.device)[None]
    return dict(geometry, root=root)


class BaselineSeed(Seed):
    def loss(self, model, spec):
        cfg = self.cfg
        ctx, bank = self.world.contexts['train'], self.data['bank']
        ids = torch.randint(len(ctx), (cfg['prompts_per_step'],), device=ctx.device)
        c = ctx[ids]
        noise = torch.randn(len(c), cfg['samples_per_prompt'], cfg['dim'], device=c.device)
        # Consume the same bank-index draws as OT for paired RNG streams. Reward
        # maximization never reads the selected teacher outputs or the geometry.
        bi = torch.randint(bank.shape[1], (len(c), cfg['samples_per_prompt']), device=c.device)
        with torch.no_grad():
            reference = sample(self.original, c, noise, cfg['sample_steps'])
        generated = sample(model, c, noise, cfg['sample_steps'])
        method = spec['method']
        if method == 'reward_full':
            alignment = -self.reward(generated, c[:, None].expand_as(generated)).mean()
        elif method == 'euclidean_full':
            alignment = self.transport(generated, bank[ids[:, None], bi], self.data['geometry'], ids, True)
        elif method == 'projected_isotropic':
            if not hasattr(self, '_isotropic'):
                self._isotropic = isotropic_geometry(self.data['geometry'])
            alignment = self.transport(generated, bank[ids[:, None], bi], self._isotropic, ids)
        else:
            raise ValueError(method)
        if method == 'projected_isotropic':
            reg = preservation(generated, reference, self.data['geometry']['U'])
        else:
            reg = (generated-reference).square().sum(-1).mean()
        return alignment + spec['lambda'] * reg, [alignment.item(), reg.item()]


def verify(root):
    """Check exact zero-penalty equivalence and independence of full-space losses from U."""
    s = BaselineSeed(root, 0)
    model = copy.deepcopy(s.original).requires_grad_(True).train()
    with torch.no_grad():
        next(model.parameters()).add_(.001)
    torch.manual_seed(123)
    loss, align, reg = ot_batch_loss(model, s.original, s.world.contexts['train'],
        s.data['bank'], s.data['geometry'], s.cfg, {'geometry': 'euclidean', 'lambda': 0.}, s.transport)
    ga = torch.autograd.grad(loss, tuple(model.parameters()))
    torch.manual_seed(123)
    new, parts = s.loss(model, dict(method='euclidean_full', **{'lambda': 0.}))
    gb = torch.autograd.grad(new, tuple(model.parameters()))
    torch.testing.assert_close(loss, new, rtol=0, atol=0)
    for a, b in zip(ga, gb):
        torch.testing.assert_close(a, b, rtol=0, atol=0)
    assert parts[1] >= reg.item() - 1e-6
    iso = isotropic_geometry(s.data['geometry'])
    torch.testing.assert_close((iso['root'] @ iso['root'].transpose(-1, -2)).diagonal(dim1=-2, dim2=-1).sum(-1),
        s.data['geometry']['Hc'].diagonal(dim1=-2, dim2=-1).sum(-1), rtol=1e-5, atol=1e-8)
    for method in ['euclidean_full', 'reward_full']:
        torch.manual_seed(124)
        a, _ = s.loss(model, dict(method=method, **{'lambda': .1}))
        ga = torch.autograd.grad(a, tuple(model.parameters()))
        old = s.data['geometry']['U']
        s.data['geometry']['U'] = torch.zeros_like(old)
        torch.manual_seed(124)
        b, _ = s.loss(model, dict(method=method, **{'lambda': .1}))
        gb = torch.autograd.grad(b, tuple(model.parameters()))
        s.data['geometry']['U'] = old
        torch.testing.assert_close(a, b, rtol=0, atol=0)
        for x, y in zip(ga, gb):
            torch.testing.assert_close(x, y, rtol=0, atol=0)
    torch.manual_seed(125)
    value, _ = s.loss(model, dict(method='projected_isotropic', **{'lambda': .1}))
    gradient = torch.autograd.grad(value, tuple(model.parameters()))
    assert torch.isfinite(value) and all(torch.isfinite(g).all() for g in gradient)
    result = dict(zero_penalty_euclidean_loss_and_gradients_exact=True,
                  full_space_losses_and_gradients_independent_of_U=True,
                  projected_metric_trace_preserved=True, projected_gradients_finite=True)
    log('baseline_verification', **result)
    return result


def main(root, config):
    root = root.resolve()
    plan = json.loads(config.read_text())
    out = root / 'supplements' / plan['name']
    out.mkdir(parents=True, exist_ok=True)
    protocol = out / 'protocol.json'
    if protocol.exists():
        assert json.loads(protocol.read_text()) == plan
    else:
        save_json(protocol, plan)
    with (out / 'run.lock').open('a') as own:
        fcntl.flock(own, fcntl.LOCK_EX | fcntl.LOCK_NB)
        dependency = root / 'supplements' / plan['after_supplement']
        save_json(out / 'status.json', dict(status='waiting_for_dense_sweep', dependency=str(dependency)))
        log('waiting_for_dense_sweep', dependency=str(dependency))
        while not (dependency / 'status.json').exists() or json.loads((dependency / 'status.json').read_text())['status'] != 'finished':
            time.sleep(30)
        with (root / 'results/campaign.lock').open('a') as shared:
            fcntl.flock(shared, fcntl.LOCK_EX)
            rows, sources, seeds, failures = [], [], {}, []
            tasks = [(seed, dict(method=method, lr=plan['lr'], **{'lambda': lam}))
                     for lam in plan['lambdas'] for method in plan['methods'] for seed in plan['seeds']]
            for index, (seed, spec) in enumerate(tasks):
                save_json(out / 'status.json', dict(status='running', completed=index, total=len(tasks), seed=seed, spec=spec))
                dest = out / 'results' / f'seed{seed}' / path_name(spec)
                if (dest / 'failed.json').exists():
                    failures.append(json.loads((dest / 'failed.json').read_text()))
                    continue
                source = dest / 'step400'
                row = completed(source, seed, spec, 400)
                if row is None and spec['method'] == 'euclidean_full' and spec['lambda'] == 0:
                    old = dict(spec, method='euclidean')
                    source = root / 'results' / f'seed{seed}' / path_name(old) / 'step400'
                    previous = completed(source, seed, old, 400)
                    assert previous is not None
                    row = dict(previous, spec=spec, reused_equivalent_spec=old)
                if row is None:
                    if seed not in seeds:
                        seeds[seed] = BaselineSeed(root, seed)
                    dest.mkdir(parents=True, exist_ok=True)
                    try:
                        train_to(seeds[seed], spec, [100, 200, 400], dest)
                    except FloatingPointError as error:
                        failure = dict(seed=seed, spec=spec, reason=str(error))
                        save_json(dest / 'failed.json', failure)
                        failures.append(failure)
                        log('baseline_numerical_failure', **failure)
                        continue
                    source = dest / 'step400'
                    row = completed(source, seed, spec, 400)
                    assert row is not None
                rows.append(row)
                sources.append(dict(seed=seed, spec=spec, source=str(source.relative_to(root))))
                save_json(out / 'baseline-metrics.json', rows)
                save_json(out / 'sources.json', sources)
                log('baseline_result', completed=len(rows), total=len(tasks), seed=seed, spec=spec)
            prior = json.loads((dependency / 'metrics.json').read_text())
            save_json(out / 'metrics.json', prior + rows)
            from .additional_baselines_report import report
            report(root, out, json.loads((dependency / 'protocol.json').read_text()))
            save_json(out / 'status.json', dict(status='finished', completed=len(rows), total=len(tasks), numerical_failures=failures))
            log('additional_baselines_finished', total=len(rows), numerical_failures=failures)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('root', type=Path)
    p.add_argument('config', type=Path)
    p.add_argument('--verify', action='store_true')
    a = p.parse_args()
    if a.verify:
        result = verify(a.root.resolve())
        out = a.root / 'supplements' / json.loads(a.config.read_text())['name']
        save_json(out / 'verification.json', result)
    else:
        main(a.root, a.config)
