"""Create immutable initializations for the two requested 360k training runs."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import uuid

import torch

from frozen_sweep_common import EXPANDED_MANIFEST, MANIFEST, MODEL_CONFIG, atomic_json


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--root', type=Path, default=Path('/opt/siglip-attention'))
    p.add_argument('--sweep', type=Path, required=True)
    p.add_argument('--epochs', type=int, default=4)
    a = p.parse_args()
    assert a.epochs > 0
    a.sweep.mkdir(parents=True, exist_ok=True)
    assert not (a.sweep / 'sweep.json').exists(), 'Use the saved configuration to resume this run'
    previous = a.root / 'transformer-10m-sweep-v1'
    settings = json.loads((previous / 'sweep.json').read_text())
    source_trial = min(settings['trials'], key=lambda t: t['learning_rate'])
    assert source_trial['learning_rate'] == 1e-5
    source_dir = previous / 'trials' / source_trial['name']
    report = json.loads((source_dir / 'session-report.json').read_text())
    assert report['status'] == 'complete' and report['step'] == report['max_steps'] == 1876
    assert (source_dir / 'finished').exists()
    checkpoint = torch.load(source_dir / 'last.pt', map_location='cpu', weights_only=True)
    assert checkpoint['step'] == 1876 and checkpoint['config']['model'] == MODEL_CONFIG
    assert checkpoint['config']['manifest'] == MANIFEST and checkpoint['config']['learning_rate'] == 1e-5
    final_epoch = torch.load(source_dir / 'epoch-04.pt', map_location='cpu', weights_only=True)
    assert all(torch.equal(v, final_epoch['head'][k]) for k, v in checkpoint['head'].items())
    assert checkpoint['optimizer']['state'] and all(int(v['step']) == 1876 for v in checkpoint['optimizer']['state'].values())
    assert settings['model'] == MODEL_CONFIG and settings['parameters'] == 9925378
    initials = a.sweep / 'initials'
    initials.mkdir(exist_ok=True)
    trials = []
    for name, lr, source, continuation in [
        ('continue-final-lr1e-5', 1e-5, source_dir / 'last.pt', True),
        ('scratch-lr3e-5', 3e-5, previous / 'initial.pt', False),
    ]:
        dest = initials / (name + '.pt')
        assert not dest.exists()
        shutil.copyfile(source, dest)
        sha = hashlib.sha256(dest.read_bytes()).hexdigest()
        assert sha == hashlib.sha256(source.read_bytes()).hexdigest()
        if not continuation:
            assert sha == settings['initial_sha256']
        dest.chmod(0o444)
        trials.append(dict(name=name, learning_rate=lr, wandb_run_id=uuid.uuid4().hex[:12],
            initial_checkpoint=str(dest.relative_to(a.sweep)), initial_sha256=sha,
            source_manifest=MANIFEST, source_step=1876 if continuation else 0,
            source_run_id=source_trial['wandb_run_id'] if continuation else None,
            source_checkpoint=str(source), resume_optimizer=continuation,
            initialization='lowest-LR final checkpoint, including AdamW moments' if continuation else 'fresh seed-329 head, no trained weights'))
    launch = dict(model=MODEL_CONFIG, parameters=9925378, manifest=EXPANDED_MANIFEST,
        data_path='/mnt/pickapic360k/run/data', expansion_cache='/mnt/pickapic360k/run/cache',
        batch_size=128, epochs=a.epochs, seed=329, train_pairs=360000, validation_pairs=6000,
        test_pairs=2000, wandb_entity='egarcial-cmu', wandb_project='329h',
        wandb_group=f'siglip2-10m-360k-b128-e{a.epochs}-20261120', wandb_required=True,
        selection='lowest full validation BCE across the two runs; test the selected checkpoint once after both complete',
        source_final_verified=True, trials=trials)
    atomic_json(a.sweep / 'sweep.json', launch)
    print(json.dumps(launch, indent=2), flush=True)


if __name__ == '__main__':
    main()
