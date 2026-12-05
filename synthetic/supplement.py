"""Additional paired settings, reusing frozen inputs and committed prior results."""
import argparse
from contextlib import ExitStack
import fcntl
import json
from pathlib import Path
import time

from .overnight import Seed, log, path_name, train_to
from .run import save_json


def recipes(plan):
    for value in plan.get('ot_lambdas', []):
        for method in ('preference', 'euclidean'):
            yield dict(method=method, lr=plan['lr'], **{'lambda': value}), [100, 200, 400]
    families = plan.get('dpo_families', [{'lr': plan['lr'], 'betas': plan.get('dpo_betas', [])}])
    for family in families:
        for value in family['betas']:
            yield dict(method='dpo', lr=family['lr'], beta=value), [400, 1200, 2400, 4000]
    if plan.get('include_sft'):
        yield dict(method='sft', lr=plan['lr']), [100, 200, 400]
    for probability in plan.get('routing_probabilities', []):
        yield dict(method='routing', probability=probability), [0]


def completed(path, seed, spec, step):
    required = ['metrics.json', 'outputs.pt']
    required += ['routing-masks.pt'] if step == 0 else ['state.pt', 'trace.json']
    if not all((path / name).is_file() for name in required):
        return None
    row = json.loads((path / 'metrics.json').read_text())
    assert (row['seed'], row['spec'], row['step']) == (seed, spec, step), str(path)
    return row


def main(root, config):
    root = root.resolve()
    plan = json.loads(config.read_text())
    out = root / 'supplements' / plan['name']
    out.mkdir(parents=True, exist_ok=True)
    protocol = out / 'protocol.json'
    if protocol.exists():
        assert json.loads(protocol.read_text()) == plan, 'Supplement protocol changed'
    else:
        save_json(protocol, plan)
    with ExitStack() as stack:
        lock = stack.enter_context((out / 'run.lock').open('a'))
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if plan.get('wait_for_campaign', True):
            save_json(out / 'status.json', dict(status='waiting_for_original_campaign'))
            log('waiting_for_original_campaign', supplement=plan['name'])
            # On a VM restart this service may start before the original runner.
            # Wait for its explicit completion rather than racing for its lock.
            original_status = root / 'results/status.json'
            while not original_status.exists() or json.loads(original_status.read_text())['status'] != 'finished':
                time.sleep(30)
            campaign = stack.enter_context((root / 'results/campaign.lock').open('a'))
            fcntl.flock(campaign, fcntl.LOCK_EX)
        seeds = {}
        rows, sources = [], []
        started = time.time()
        source_roots = [root / p for p in plan['reuse_results']]
        source_roots.append(out / 'results')
        tasks = [(seed, spec, markers) for spec, markers in recipes(plan) for seed in plan['seeds']]
        for index, (seed, spec, markers) in enumerate(tasks):
            dest = out / 'results' / f'seed{seed}' / path_name(spec)
            row, source = None, None
            for candidate in source_roots:
                path = candidate / f'seed{seed}' / path_name(spec) / f'step{markers[-1]}'
                row = completed(path, seed, spec, markers[-1])
                if row is not None:
                    source = path
                    break
            save_json(out / 'status.json', dict(status='running', completed=index, total=len(tasks),
                       seed=seed, spec=spec, reused=row is not None, started=started))
            if row is None:
                assert spec['method'] != 'routing', 'Routing controls must already exist'
                if seed not in seeds:
                    seeds[seed] = Seed(root, seed)
                dest.mkdir(parents=True, exist_ok=True)
                train_to(seeds[seed], spec, markers, dest)
                source = dest / f'step{markers[-1]}'
                row = completed(source, seed, spec, markers[-1])
                assert row is not None
            rows.append(row)
            sources.append(dict(seed=seed, spec=spec, step=markers[-1],
                                source=str(source.relative_to(root))))
            save_json(out / 'metrics.json', rows)
            save_json(out / 'sources.json', sources)
            log('supplement_result', supplement=plan['name'], completed=len(rows), total=len(tasks),
                seed=seed, spec=spec, source=str(source))
        if plan.get('make_report'):
            from .supplement_report import report
            report(root, out, plan)
        save_json(out / 'status.json', dict(status='finished', completed=len(rows), total=len(tasks),
                                           started=started, finished=time.time()))
        log('supplement_finished', supplement=plan['name'], total=len(rows))


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('root', type=Path)
    p.add_argument('config', type=Path)
    args = p.parse_args()
    main(args.root, args.config)
