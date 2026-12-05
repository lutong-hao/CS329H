"""Read-only, paired audit of the warm start and completed frozen-head run.

Uses no test examples and writes only to a new diagnostic directory. Both
checkpoints see identical rows in eval mode with the production BF16 forward.
"""
import argparse
import hashlib
import json
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from attention_large import LargeAttentionReward, CONFIG
from common import dataset


class ReadOnlyCache:
    def __init__(self, root, run, signature):
        parent = root / 'attention-cache'
        extra = run / 'cache'
        old = json.loads((parent / 'index.json').read_text())
        new = json.loads((extra / 'index.json').read_text())
        assert new['manifest'] == signature
        assert new['parent_manifest'] == old['manifest']
        assert new['revision'] == old['revision']
        self.maps = [{k: {v: i for i, v in enumerate(meta[k])}
                      for k in ('image', 'text')}
                     for meta in ({'image': old['images'], 'text': old['texts']}, new['keys'])]
        names = ('image', 'text', 'mask', 'image_pooled', 'text_pooled', 'image_done', 'text_done')
        self.arrays = [{k: np.load(p / (k + '.npy'), mmap_mode='r') for k in names}
                       for p in (parent, extra)]
        assert all(a[k + '_done'].all() for a in self.arrays for k in ('image', 'text'))
        self.scale = json.loads((parent / 'scale.json').read_text())['native_scale']

    def take(self, name, keys):
        kind = 'text' if name == 'mask' or name.startswith('text') else 'image'
        rows = []
        for key in keys:
            layer = 0 if key in self.maps[0][kind] else 1
            rows.append(self.arrays[layer][name][self.maps[layer][kind][key]])
        return torch.from_numpy(np.stack(rows)).float()

    def batch(self, rows):
        text = [r['prompt'] for r in rows] * 2
        images = [r['images'][j] for j in (0, 1) for r in rows]
        native = self.scale * (self.take('text_pooled', text) * self.take('image_pooled', images)).sum(-1)
        return self.take('text', text), self.take('mask', text).bool(), self.take('image', images), native


def metrics(z, y):
    assert torch.isfinite(z).all() and set(y.tolist()) <= {0., 1.}
    correct = torch.where(z == 0, .5, ((z > 0) == y).float())
    return dict(pairs=len(y), loss=float(F.binary_cross_entropy_with_logits(z, y)),
                accuracy=float(correct.mean()), correct=float(correct.sum()),
                zero_logits=int((z == 0).sum()), mean_abs_logit=float(z.abs().mean()))


def write(path, value):
    path.write_text(json.dumps(value, indent=2) + '\n')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, default=Path('/opt/siglip-attention'))
    parser.add_argument('--out', type=Path, required=True)
    a = parser.parse_args()
    a.out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(4)
    torch.manual_seed(20261119)
    run = a.root / 'large-frozen-60k-v1'
    splits, signature = dataset(a.root / 'large-attention-v1/data', (60000, 6000, 2000))
    assert signature == '498f0fe9a890a66cb218421474b20bb34c0a6a91303a99bf8eaad80a5b5d355b'
    cache = ReadOnlyCache(a.root, run, signature)
    paths = {'initial': run / 'source-best-step600.pt', 'final': run / 'results/best.pt'}
    states, models = {}, {}
    report = dict(manifest=signature, test_used=False, seed=20261119,
                  mode='eval; dropout off; production BF16 autocast; FP32 weights', checkpoints={})
    for name, path in paths.items():
        checkpoint = torch.load(path, map_location='cpu', weights_only=True)
        assert checkpoint['settings']['config'] == CONFIG and checkpoint['settings']['frozen_encoder']
        states[name] = checkpoint['head']
        models[name] = LargeAttentionReward().eval().requires_grad_(False)
        models[name].load_state_dict(states[name])
        report['checkpoints'][name] = dict(path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
            step=checkpoint['step'], manifest=checkpoint['manifest'],
            native_weight=float(models[name].log_native_weight.exp()),
            parameter_dtypes=sorted({str(p.dtype) for p in models[name].parameters()}))
    groups = defaultdict(lambda: dict(parameters=0, changed=0, initial_squared_norm=0., delta_squared_norm=0.))
    unchanged = []
    for key, initial in states['initial'].items():
        final = states['final'][key]
        group = '.'.join(key.split('.')[:2]) if key.startswith(('blocks.', 'resampler.')) else key.split('.')[0]
        item = groups[group]
        item['parameters'] += initial.numel()
        item['changed'] += int((initial != final).sum())
        item['initial_squared_norm'] += float(initial.double().square().sum())
        item['delta_squared_norm'] += float((final.double() - initial.double()).square().sum())
        if torch.equal(initial, final): unchanged.append(key)
    for item in groups.values():
        item['relative_l2_change'] = (item['delta_squared_norm'] / max(item['initial_squared_norm'], 1e-30)) ** .5
    report['weight_changes'] = dict(groups=groups, unchanged_tensors=unchanged,
        changed_parameters=sum(x['changed'] for x in groups.values()),
        parameters=sum(x['parameters'] for x in groups.values()))
    del states
    last = torch.load(run / 'results/last.pt', map_location='cpu', weights_only=True)
    report['optimizer'] = dict(steps=sorted({int(s['step']) for s in last['optimizer']['state'].values()}),
        tensors_with_state=len(last['optimizer']['state']),
        nonzero_first_moments=sum(bool(s['exp_avg'].count_nonzero()) for s in last['optimizer']['state'].values()),
        best_equals_last=all(torch.equal(v, last['head'][k]) for k, v in models['final'].state_dict().items()))
    del last
    write(a.out / 'weights.json', report)
    indices = torch.randperm(60000, generator=torch.Generator().manual_seed(20261119))[:4096].tolist()
    selected = [(i, splits['train'][i]) for i in indices]
    write(a.out / 'train-indices.json', indices)
    report['evaluations'] = {}
    for split, selected_rows, boundary in (
        ('validation', list(enumerate(splits['validation'])), 1500),
        ('train_fixed', selected, 18000),
    ):
        started = time.monotonic()
        records = []
        with torch.inference_mode(), (a.out / (split + '.jsonl')).open('w') as f:
            for start in range(0, len(selected_rows), 4):
                selected_batch = selected_rows[start:start + 4]
                rows = [r for _, r in selected_batch]
                inputs = cache.batch(rows)
                native_left, native_right = inputs[3].chunk(2)
                native = native_left - native_right
                values = {}
                for name, model in models.items():
                    with torch.autocast('cpu', dtype=torch.bfloat16):
                        left, right = model(*inputs).chunk(2)
                    values[name] = left - right
                for j, (idx, row) in enumerate(selected_batch):
                    record = dict(pair_id=row['pair_id'], prompt_key=row['prompt_key'], index=idx,
                        cohort='original' if idx < boundary else 'added', label=row['label'],
                        native=float(native[j]), **{name: float(z[j]) for name, z in values.items()})
                    records.append(record)
                    f.write(json.dumps(record) + '\n')
                if start % 1000 == 0:
                    print('AUDIT_PROGRESS', split, start, len(selected_rows), round(time.monotonic() - started, 1), flush=True)
        results = {}
        for cohort in ('all', 'original', 'added'):
            group = records if cohort == 'all' else [r for r in records if r['cohort'] == cohort]
            y = torch.tensor([r['label'] for r in group], dtype=torch.float32)
            z = {k: torch.tensor([r[k] for r in group]) for k in ('initial', 'final', 'native')}
            item = {k: metrics(v, y) for k, v in z.items()}
            for name in models:
                item[name + '_head_without_native'] = metrics(z[name] - report['checkpoints'][name]['native_weight'] * z['native'], y)
            initial_correct, final_correct = (z['initial'] > 0) == y, (z['final'] > 0) == y
            item['paired'] = dict(
                flips=int(((z['initial'] > 0) != (z['final'] > 0)).sum()),
                wrong_to_right=int((~initial_correct & final_correct).sum()),
                right_to_wrong=int((initial_correct & ~final_correct).sum()),
                correlation=float(torch.corrcoef(torch.stack([z['initial'], z['final']]))[0, 1]),
                mean_abs_logit_change=float((z['final'] - z['initial']).abs().mean()),
                delta_loss=item['final']['loss'] - item['initial']['loss'])
            results[cohort] = item
        report['evaluations'][split] = results
        write(a.out / 'report.json', report)
        print('AUDIT_EVAL', split, json.dumps(results), flush=True)
    print('AUDIT_COMPLETE', flush=True)


if __name__ == '__main__':
    main()
