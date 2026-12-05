"""Validate expanded cache routing and exact resume for both initializations."""
import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time

import torch

from common import dataset
from frozen_sweep_common import FrozenCache, EXPANDED_MANIFEST, atomic_json, make_head, pair_logits


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--root', type=Path, default=Path('/opt/siglip-attention'))
    p.add_argument('--sweep', type=Path, required=True)
    a = p.parse_args()
    torch.set_num_threads(1)
    launch = json.loads((a.sweep / 'sweep.json').read_text())
    rows, signature = dataset(Path(launch['data_path']), (360000, 6000, 2000))
    assert signature == EXPANDED_MANIFEST
    cache = FrozenCache(a.root, launch['expansion_cache'])
    cache.validate_coverage(row for split in rows.values() for row in split)
    parent = FrozenCache(a.root)
    old_rows = [rows['train'][0], rows['validation'][0]]
    for left, right in zip(parent.batch(old_rows), cache.batch(old_rows)):
        assert torch.equal(left, right)
    head = make_head().eval()
    new_rows = rows['train'][-2:]
    assert any(cache.locations['image'][im][0] >= 2 for row in new_rows for im in row['images'])
    with torch.inference_mode():
        z, _ = pair_logits(head, cache, new_rows)
        swapped, _ = pair_logits(head, cache, [dict(row, images=row['images'][::-1]) for row in new_rows])
        torch.testing.assert_close(z, -swapped, atol=.01, rtol=.01)
    del cache, parent, head, rows
    checked = []
    for trial in launch['trials']:
        states = []
        for mode in ['continuous', 'resumed']:
            run = a.sweep / 'smoke' / trial['name'] / mode
            run.mkdir(parents=True, exist_ok=False)
            (run / 'initials').symlink_to(a.sweep / 'initials', target_is_directory=True)
            atomic_json(run / 'sweep.json', launch)
            (run / 'deadline').write_text(str(time.time() + 1800))
            cmd = [sys.executable, str(Path(__file__).with_name('train_frozen_sweep.py')),
                   '--root', str(a.root), '--sweep', str(run), '--trial', trial['name'],
                   '--threads', '1', '--microbatch', '8', '--smoke', '--no-wandb']
            if mode == 'resumed':
                subprocess.run(cmd + ['--stop-after', '1'], check=True)
            subprocess.run(cmd, check=True)
            states.append(torch.load(run / 'trials' / trial['name'] / 'last.pt', weights_only=True, map_location='cpu'))
        left, right = states
        assert left['step'] == right['step'] == 2
        assert left['config'] == right['config']
        assert torch.equal(left['rng'], right['rng'])
        assert all(torch.equal(v, right['head'][k]) for k, v in left['head'].items())
        for key, values in left['optimizer']['state'].items():
            assert all(torch.equal(v, right['optimizer']['state'][key][k]) for k, v in values.items())
        expected_step = trial['source_step'] + 2 if trial['resume_optimizer'] else 2
        assert all(int(v['step']) == expected_step for v in left['optimizer']['state'].values())
        original = torch.load(a.sweep / trial['initial_checkpoint'], weights_only=True, map_location='cpu')
        assert any(not torch.equal(v, original['head'][k]) for k, v in left['head'].items())
        checked.append(dict(trial=trial['name'], exact_resume=True, optimizer_step=expected_step, weights_changed=True))
        del states, left, right, original
    atomic_json(a.sweep / 'smoke-passed.json', dict(manifest=signature, all_rows_have_features=True,
        parent_cache_bitwise_identical=True, expanded_pair_swap=True, trials=checked,
        epochs=launch['epochs'], batch_size=128))
    print('EXPANDED_SMOKE_PASSED', flush=True)


if __name__ == '__main__':
    main()
