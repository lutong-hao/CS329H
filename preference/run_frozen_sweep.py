"""Prepare, supervise, and select independent cached-feature training trials."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import uuid

from frozen_sweep_common import atomic_json


def prepare(sweep):
    import torch
    from common import save
    from frozen_sweep_common import MODEL_CONFIG, MANIFEST, make_head
    sweep.mkdir(parents=True, exist_ok=True)
    if (sweep / 'sweep.json').exists():
        return json.loads((sweep / 'sweep.json').read_text())
    head = make_head()
    save(sweep / 'initial.pt', dict(head=head.state_dict(), rng=torch.get_rng_state(),
                                  config=MODEL_CONFIG, manifest=MANIFEST))
    settings = dict(model=MODEL_CONFIG, parameters=sum(p.numel() for p in head.parameters()),
        batch_size=128, epochs=4, seed=329, train_pairs=60000, validation_pairs=6000,
        test_pairs=2000, initial_sha256=hashlib.sha256((sweep / 'initial.pt').read_bytes()).hexdigest(),
        data_cache='existing frozen SigLIP2, strictly read-only',
        selection='Select lowest full validation BCE across all trials/epochs, then test selected model once',
        wandb_entity='egarcial-cmu', wandb_project='329h',
        trials=[dict(name='lr-' + name, learning_rate=lr, wandb_run_id=uuid.uuid4().hex[:12])
                for name, lr in [('1e-5', 1e-5), ('3e-5', 3e-5), ('1e-4', 1e-4), ('3e-4', 3e-4)]])
    atomic_json(sweep / 'sweep.json', settings)
    return settings


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--root', type=Path, default=Path('/opt/siglip-attention'))
    p.add_argument('--sweep', type=Path, required=True)
    p.add_argument('--prepare-only', action='store_true')
    p.add_argument('--workers', type=int, default=4)
    p.add_argument('--threads', type=int, default=1)
    p.add_argument('--microbatch', type=int, default=8)
    a = p.parse_args()
    launch = prepare(a.sweep)
    if a.prepare_only:
        print(json.dumps(launch), flush=True)
        return
    assert (a.sweep / 'smoke-passed.json').exists()
    deadline = float((a.sweep / 'deadline').read_text())
    stopping = False
    def stop(*_):
        nonlocal stopping
        stopping = True
    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    pending = [t for t in launch['trials'] if not (a.sweep / 'trials' / t['name'] / 'finished').exists()]
    active, results = {}, {}
    atomic_json(a.sweep / 'execution.json', dict(workers=a.workers, threads=a.threads,
        microbatch=a.microbatch, deadline=deadline, started_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())))
    while pending or active:
        while pending and len(active) < a.workers and not stopping and time.time() < deadline - 600:
            trial = pending.pop(0)
            log = (a.sweep / (trial['name'] + '.log')).open('a')
            env = dict(os.environ, OMP_NUM_THREADS=str(a.threads), MKL_NUM_THREADS=str(a.threads),
                       OPENBLAS_NUM_THREADS='1', PYTHONDONTWRITEBYTECODE='1', PYTHONUNBUFFERED='1')
            cmd = [sys.executable, str(Path(__file__).with_name('train_frozen_sweep.py')),
                   '--root', str(a.root), '--sweep', str(a.sweep), '--trial', trial['name'],
                   '--threads', str(a.threads), '--microbatch', str(a.microbatch)]
            active[trial['name']] = (subprocess.Popen(cmd, stdout=log, stderr=log, env=env), log)
        if stopping or time.time() >= deadline - 240:
            for child, _ in active.values(): child.terminate()
            stopping = True
        for name, (child, log) in list(active.items()):
            if child.poll() is not None:
                log.close(); results[name] = child.returncode; del active[name]
                if child.returncode != 0:
                    stopping = True
        atomic_json(a.sweep / 'supervisor-progress.json', dict(active=list(active),
            pending=[t['name'] for t in pending], exits=results, stopping=stopping))
        if stopping and not active:
            break
        if pending and not active and time.time() >= deadline - 600:
            break
        time.sleep(10)
    reports = {}
    for trial in launch['trials']:
        path = a.sweep / 'trials' / trial['name'] / 'session-report.json'
        if path.exists(): reports[trial['name']] = json.loads(path.read_text())
    complete = len(reports) == len(launch['trials']) and all(r['status'] == 'complete' for r in reports.values())
    summary = dict(status='complete' if complete else 'paused_or_failed', trials=reports)
    if complete:
        selected = min(reports, key=lambda k: reports[k]['best_validation_loss'])
        summary.update(selected_trial=selected, selected_step=reports[selected]['best_step'],
                       selected_validation_loss=reports[selected]['best_validation_loss'])
        atomic_json(a.sweep / 'selection.json', summary)
        if not (a.sweep / 'test-report.json').exists() and time.time() < deadline - 120:
            subprocess.run([sys.executable, str(Path(__file__).with_name('test_frozen_sweep_winner.py')),
                '--root', str(a.root), '--sweep', str(a.sweep), '--trial', selected], check=True)
        if (a.sweep / 'test-report.json').exists():
            (a.sweep / 'finished').touch()
        else:
            summary['status'] = 'training_complete_test_pending'
    atomic_json(a.sweep / 'session-report.json', summary)
    print(json.dumps(summary), flush=True)


if __name__ == '__main__':
    main()
