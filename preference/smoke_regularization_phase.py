"""Prove phase changes retain state and resume exactly before production use."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import torch

from common import save
from frozen_sweep_common import atomic_json
from regularization_phase import switch_phase


def equal(a, b):
    if isinstance(a, torch.Tensor):
        return isinstance(b, torch.Tensor) and torch.equal(a, b)
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(equal(v, b[k]) for k, v in a.items())
    if isinstance(a, (list, tuple)):
        return len(a) == len(b) and all(equal(x, y) for x, y in zip(a, b))
    return a == b


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--sweep', type=Path, required=True)
    p.add_argument('--source', type=Path, required=True)
    a = p.parse_args()
    torch.set_num_threads(1)
    request = json.loads((a.sweep / 'very-strong-phase-request.json').read_text())
    old = torch.load(a.source, map_location='cpu', weights_only=True)
    changed = switch_phase(old, **request)
    for key in old:
        if key not in ('config', 'optimizer'):
            assert equal(old[key], changed[key]), key
    assert equal(old['optimizer']['state'], changed['optimizer']['state'])
    before = old['optimizer']['param_groups']
    after = changed['optimizer']['param_groups']
    for i in range(2):
        assert equal({k: v for k, v in before[i].items() if k != 'weight_decay'},
                     {k: v for k, v in after[i].items() if k != 'weight_decay'})
    assert after[0]['weight_decay'] == .2 and after[1]['weight_decay'] == 0
    assert changed['config']['dropout'] == changed['config']['model']['dropout'] == .4
    for k in ('learning_rate', 'warmup_updates', 'epochs', 'batch_size', 'schedule'):
        assert old['config'][k] == changed['config'][k]
    name = old['config']['name']
    launch = json.loads((a.sweep / 'sweep.json').read_text())
    trial = next(t for t in launch['trials'] if t['name'] == name)
    trial.update(dropout=.4, weight_decay=.2, wandb_run_id=request['wandb_run_id'],
        wandb_name=request['wandb_name'], regularization_phase=changed['config']['regularization_phase'])
    launch['trials'] = [trial]
    steps = old['step']
    states = []
    for mode in ('continuous', 'resumed'):
        run = a.sweep / 'preflight-very-strong-phase' / mode
        (run / 'trials' / name).mkdir(parents=True, exist_ok=False)
        (run / 'initials').symlink_to(a.sweep / 'initials', target_is_directory=True)
        (run / 'deadline').write_text((a.sweep / 'deadline').read_text())
        atomic_json(run / 'sweep.json', launch)
        save(run / 'trials' / name / 'last.pt', changed)
        cmd = [sys.executable, str(Path(__file__).with_name('train_frozen_sweep.py')),
            '--sweep', str(run), '--trial', name, '--threads', '2', '--microbatch', '8', '--no-wandb']
        if mode == 'resumed':
            subprocess.run(cmd + ['--stop-after', str(steps + 1)], check=True)
        subprocess.run(cmd + ['--stop-after', str(steps + 2)], check=True)
        states.append(torch.load(run / 'trials' / name / 'last.pt', map_location='cpu', weights_only=True))
    assert equal(states[0], states[1]), 'Interrupted and uninterrupted phase states differ'
    assert states[0]['step'] == steps + 2
    assert not equal(states[0]['head'], changed['head'])
    assert states[0]['optimizer']['param_groups'][0]['weight_decay'] == .2
    proof = dict(source_step=steps, final_step=steps+2, dropout=.4, weight_decay=.2,
        source_weights_rng_history_preserved=True, optimizer_moments_preserved=True,
        learning_rate_schedule_preserved=True, epoch_target_preserved=True,
        exact_resume=True, weights_updated=True)
    atomic_json(a.sweep / 'preflight-very-strong-phase' / 'passed.json', proof)
    print(json.dumps(proof), flush=True)


if __name__ == '__main__':
    main()
