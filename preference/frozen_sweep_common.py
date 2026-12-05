"""Shared configuration and strictly read-only feature cache for the 10M sweep."""
import json
from pathlib import Path

import numpy as np
import torch

from attention_large import CONFIG, LargeAttentionReward

MODEL_CONFIG = dict(CONFIG, width=256, blocks=3, feedforward=1024)
MANIFEST = '498f0fe9a890a66cb218421474b20bb34c0a6a91303a99bf8eaad80a5b5d355b'
PARENT = 'ac833b05eb3c2fa1399d544120979ada68dda6800b453b9e15c320fabdd7681c'
REVISION = 'dd658faac399427308559e2c3ac1e99cbe43845d'
EXPANDED_MANIFEST = 'e83906145b67a801e5f1b76532c92f3baebca376c301138026d090ef543e4e42'


def atomic_json(path, value):
    path = Path(path)
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(value, indent=2) + '\n')
    temp.replace(path)


def make_head(seed=329, *, model_config=None):
    torch.manual_seed(seed)
    return LargeAttentionReward(MODEL_CONFIG if model_config is None else model_config)


class FrozenCache:
    def __init__(self, root, expansion=None):
        root = Path(root)
        paths = (root / 'attention-cache', root / 'large-frozen-60k-v1/cache')
        old, new = [json.loads((p / 'index.json').read_text()) for p in paths]
        assert old['manifest'] == PARENT and new['manifest'] == MANIFEST
        assert new['parent_manifest'] == PARENT
        assert old['revision'] == new['revision'] == REVISION
        self.maps = [{k: {v: i for i, v in enumerate(meta[k])} for k in ('image', 'text')}
                     for meta in ({'image': old['images'], 'text': old['texts']}, new['keys'])]
        names = ('image', 'text', 'mask', 'image_pooled', 'text_pooled', 'image_done', 'text_done')
        self.arrays = [{k: np.load(p / (k + '.npy'), mmap_mode='r') for k in names} for p in paths]
        assert all(a[k + '_done'].all() for a in self.arrays for k in ('image', 'text'))
        self.scale = json.loads((paths[0] / 'scale.json').read_text())['native_scale']
        if expansion is not None:
            expansion = Path(expansion)
            spec = json.loads((expansion / 'index.json').read_text())
            status = json.loads((expansion / 'status.json').read_text())
            assert spec['manifest'] == status['manifest'] == EXPANDED_MANIFEST
            assert spec['revision'] == REVISION and status['complete']
            assert status['exit_codes'] == [0] * spec['workers']
            parent_keys = {kind: set().union(*(m[kind] for m in self.maps)) for kind in ('image', 'text')}
            for kind in parent_keys:
                assert not parent_keys[kind].intersection(spec['keys'][kind])
            for worker in range(spec['workers']):
                folder = expansion / f'worker-{worker:03d}'
                meta = json.loads((folder / 'index.json').read_text())
                assert meta['manifest'] == EXPANDED_MANIFEST and meta['revision'] == REVISION
                assert meta['worker'] == worker and meta['workers'] == spec['workers']
                assert meta['keys'] == {k: v[worker::spec['workers']] for k, v in spec['keys'].items()}
                arrays = {k: np.load(folder / (k + '.npy'), mmap_mode='r') for k in names}
                for kind, length in [('image', 576), ('text', 64)]:
                    n = len(meta['keys'][kind])
                    assert arrays[kind].shape == (n, length, 1152)
                    assert arrays[kind].dtype == np.float16
                    assert arrays[kind + '_pooled'].shape == (n, 1152)
                    assert arrays[kind + '_done'].shape == (n,) and arrays[kind + '_done'].all()
                assert arrays['mask'].shape == (len(meta['keys']['text']), 64)
                assert json.loads((folder / 'scale.json').read_text())['native_scale'] == self.scale
                self.maps.append({k: {v: i for i, v in enumerate(meta['keys'][k])} for k in ('image', 'text')})
                self.arrays.append(arrays)
        self.locations = {kind: {} for kind in ('image', 'text')}
        for layer, mapping in enumerate(self.maps):
            for kind in self.locations:
                for key, index in mapping[kind].items():
                    assert key not in self.locations[kind], 'Duplicate feature key'
                    self.locations[kind][key] = (layer, index)

    def validate_coverage(self, rows):
        for row in rows:
            assert row['prompt'] in self.locations['text']
            assert all(key in self.locations['image'] for key in row['images'])

    def take(self, name, keys):
        kind = 'text' if name == 'mask' or name.startswith('text') else 'image'
        values = []
        for key in keys:
            layer, index = self.locations[kind][key]
            values.append(self.arrays[layer][name][index])
        return torch.from_numpy(np.stack(values)).float()

    def batch(self, rows):
        text = [r['prompt'] for r in rows] * 2
        images = [r['images'][j] for j in (0, 1) for r in rows]
        native = self.scale * (self.take('text_pooled', text) * self.take('image_pooled', images)).sum(-1)
        return self.take('text', text), self.take('mask', text).bool(), self.take('image', images), native


def pair_logits(head, cache, rows, *, bf16=True):
    with torch.autocast('cpu', dtype=torch.bfloat16, enabled=bf16):
        scores = head(*cache.batch(rows))
    left, right = scores.chunk(2)
    return left - right, torch.tensor([r['label'] for r in rows], dtype=torch.float32)
