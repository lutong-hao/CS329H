"""Evaluate the fixed best attention head on the original held-out v2 test split."""
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from attention import AttentionReward, CONFIG, SIZES
from common import dataset, predictions
from evaluate import run
from siglip import REV


@torch.inference_mode()
def main():
    root = Path('/opt/siglip-attention')
    out = root / 'checkpoint-test'
    out.mkdir(exist_ok=True)
    path = root / 'geometry-analysis/source-best.pt'
    state = torch.load(path, map_location='cpu', weights_only=True)
    splits, signature = dataset(root / 'overnight-data', SIZES)
    assert state['manifest'] == signature and state['revision'] == REV
    assert state['settings']['config'] == CONFIG
    head = AttentionReward().eval().requires_grad_(False)
    head.load_state_dict(state['head'], strict=True)
    torch.set_num_threads(4)
    cache = root / 'attention-cache'
    info = json.loads((cache / 'index.json').read_text())
    assert info['manifest'] == signature and info['revision'] == REV
    arrays = {name: np.load(cache / (name + '.npy'), mmap_mode='r') for name in
              ['image', 'image_pooled', 'text', 'text_pooled', 'mask', 'image_done', 'text_done']}
    ti, vi = ({v: i for i, v in enumerate(info[k])} for k in ['texts', 'images'])
    scale = json.loads((cache / 'scale.json').read_text())['native_scale']

    def take(name, indices):
        return torch.from_numpy(np.array(arrays[name][indices], copy=True)).float()

    for split in ['validation', 'test']:
        rows = splits[split]
        learned, baseline = [], []
        for start in range(0, len(rows), 8):
            batch = rows[start:start + 8]
            t = [ti[r['prompt']] for r in batch] * 2
            v = [vi[r['images'][j]] for j in [0, 1] for r in batch]
            assert arrays['text_done'][t].all() and arrays['image_done'][v].all()
            native = scale * (take('text_pooled', t) * take('image_pooled', v)).sum(-1)
            with torch.autocast('cpu', dtype=torch.bfloat16):
                score = head(take('text', t), take('mask', t).bool(), take('image', v), native)
            a, b = score.chunk(2)
            learned.append(a - b)
            a, b = native.chunk(2)
            baseline.append(a - b)
        predictions(out / f'attention-{split}.jsonl', rows, torch.cat(learned), signature)
        predictions(out / f'native-{split}.jsonl', rows, torch.cat(baseline), signature)
        print('PREDICTIONS_DONE', split, len(rows), flush=True)
    run(root / 'overnight-data', out / 'report.json', None, None, SIZES,
        extra_models=[('native', out), ('attention', out)])
    report = json.loads((out / 'report.json').read_text())
    report.update(checkpoint_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                  checkpoint_selection=state['metrics'], trainable_head_parameters=sum(p.numel() for p in head.parameters()),
                  test_pairs=len(splits['test']), test_prompts=len({r['prompt_key'] for r in splits['test']}),
                  split_description='Existing Pick-a-Pic v2 subset; binary non-tie labels; prompt, UID and decoded-image disjoint from training and validation',
                  benchmark_warning='Not the original 500-pair Pick-a-Pic v1 test_unique benchmark; different split and tie treatment')
    (out / 'report.json').write_text(json.dumps(report, indent=2) + '\n')
    (out / 'success').touch()
    print('CHECKPOINT_TEST_RESULTS', json.dumps(report), flush=True)


if __name__ == '__main__':
    main()
