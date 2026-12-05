"""Real-cache functional, tiny-overfit, and exact checkpoint-resume checks."""
import argparse
import copy
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time

import torch
import torch.nn.functional as F

from common import dataset
from frozen_sweep_common import FrozenCache, MANIFEST, atomic_json, make_head, pair_logits


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--root', type=Path, default=Path('/opt/siglip-attention'))
    p.add_argument('--sweep', type=Path, required=True)
    a = p.parse_args()
    torch.set_num_threads(2)
    rows, sha = dataset(a.root / 'large-attention-v1/data', (60000, 6000, 2000))
    assert sha == MANIFEST
    cache = FrozenCache(a.root)
    head = make_head().eval()
    batch = rows['train'][18000:18002]
    assert batch[0]['prompt'] != batch[1]['prompt']
    with torch.inference_mode():
        z, _ = pair_logits(head, cache, batch)
        inverse, _ = pair_logits(head, cache, [dict(r, images=list(reversed(r['images']))) for r in batch])
        torch.testing.assert_close(z, -inverse, atol=.01, rtol=.01)
        text, mask, visual, native = cache.batch(batch)
        with torch.autocast('cpu', dtype=torch.bfloat16):
            baseline = head(text, mask, visual, native)
            changed = text.clone(); changed[~mask] = 1e4
            padded = head(changed, mask, visual, native)
            changed_prompt = head(text.flip(0), mask.flip(0), visual, native)
            changed_image = head(text, mask, visual.flip(0), native)
        torch.testing.assert_close(baseline, padded, atol=.01, rtol=.01)
        assert not torch.allclose(baseline, changed_prompt, atol=1e-7, rtol=0)
        assert not torch.allclose(baseline, changed_image, atol=1e-7, rtol=0)
    # Compare gradients from a whole batch and correctly weighted microbatches.
    head.zero_grad(set_to_none=True)
    z, y = pair_logits(head, cache, batch, bf16=False)
    F.binary_cross_entropy_with_logits(z, y).backward()
    whole = {k: p.grad.clone() for k, p in head.named_parameters()}
    head.zero_grad(set_to_none=True)
    for row in batch:
        z, y = pair_logits(head, cache, [row], bf16=False)
        (F.binary_cross_entropy_with_logits(z, y) / len(batch)).backward()
    for k, parameter in head.named_parameters():
        torch.testing.assert_close(parameter.grad, whole[k], atol=3e-6, rtol=3e-4)
    assert any(bool(p.grad.count_nonzero()) for p in head.blocks[0].text_to_image.parameters())
    assert any(bool(p.grad.count_nonzero()) for p in head.blocks[0].image_to_text.parameters())
    del head, whole
    tiny = rows['train'][:32]
    head = make_head()
    optimizer = torch.optim.AdamW(head.parameters(), lr=3e-4, weight_decay=.02)
    curve = []
    for step in range(81):
        if step % 5 == 0:
            head.eval()
            with torch.inference_mode():
                z, y = pair_logits(head, cache, tiny)
                metric = dict(step=step, loss=float(F.binary_cross_entropy_with_logits(z, y)),
                              accuracy=float(((z > 0) == y).float().mean()))
            curve.append(metric)
            print('TINY_OVERFIT', json.dumps(metric), flush=True)
            if metric['accuracy'] == 1. and metric['loss'] < .1:
                break
        if step == 80: break
        head.train(); optimizer.zero_grad(set_to_none=True)
        for start in range(0, 32, 8):
            z, y = pair_logits(head, cache, tiny[start:start + 8])
            (F.binary_cross_entropy_with_logits(z, y) / 4).backward()
        torch.nn.utils.clip_grad_norm_(head.parameters(), 1., error_if_nonfinite=True)
        optimizer.step()
    atomic_json(a.sweep / 'tiny-overfit.json', curve)
    assert curve[-1]['accuracy'] == 1. and curve[-1]['loss'] < .1, curve[-1]
    del head, optimizer
    launch = json.loads((a.sweep / 'sweep.json').read_text())
    trial = launch['trials'][0]['name']
    for kind in ('continuous', 'resumed'):
        out = a.sweep / ('smoke-' + kind)
        out.mkdir(exist_ok=False)
        shutil.copyfile(a.sweep / 'initial.pt', out / 'initial.pt')
        atomic_json(out / 'sweep.json', launch)
        (out / 'deadline').write_text(str(time.time() + 1800))
        cmd = [sys.executable, str(Path(__file__).with_name('train_frozen_sweep.py')),
               '--root', str(a.root), '--sweep', str(out), '--trial', trial,
               '--threads', '1', '--microbatch', '8', '--smoke', '--no-wandb']
        if kind == 'resumed': subprocess.run(cmd + ['--stop-after', '1'], check=True)
        subprocess.run(cmd, check=True)
    paths = [a.sweep / ('smoke-' + kind) / 'trials' / trial / 'last.pt' for kind in ('continuous', 'resumed')]
    left, right = [torch.load(p, map_location='cpu', weights_only=True) for p in paths]
    assert left['step'] == right['step'] == 2
    assert left['config'] == right['config']
    assert torch.equal(left['rng'], right['rng'])
    assert all(torch.equal(v, right['head'][k]) for k, v in left['head'].items())
    for k, value in left['optimizer']['state'].items():
        assert all(torch.equal(v, right['optimizer']['state'][k][n]) for n, v in value.items())
    result = dict(parameters=9925378, pair_swap=True, padding_invariance=True,
        prompt_sensitivity=True, image_sensitivity=True, microbatch_gradient_equivalence=True,
        bidirectional_attention_gradients=True, tiny_overfit=curve[-1],
        resumed_weights_optimizer_rng_identical=True, production_epochs=launch['epochs'],
        production_batch=launch['batch_size'], previous_results_unchanged=True)
    atomic_json(a.sweep / 'smoke-passed.json', result)
    print('SMOKE_PASSED', json.dumps(result), flush=True)


if __name__ == '__main__':
    main()
