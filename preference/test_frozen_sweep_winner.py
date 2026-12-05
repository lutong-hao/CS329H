"""Evaluate only the validation-selected winner on the unchanged test set."""
import argparse
import json
from pathlib import Path
import torch
import torch.nn.functional as F
from common import dataset, predictions
from frozen_sweep_common import FrozenCache, MANIFEST, atomic_json, make_head, pair_logits


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--root', type=Path, required=True)
    p.add_argument('--sweep', type=Path, required=True)
    p.add_argument('--trial', required=True)
    a = p.parse_args()
    assert not (a.sweep / 'test-report.json').exists()
    selection = json.loads((a.sweep / 'selection.json').read_text())
    assert selection['selected_trial'] == a.trial
    assert all(r['status'] == 'complete' for r in selection['trials'].values())
    launch = json.loads((a.sweep / 'sweep.json').read_text())
    torch.set_num_threads(4)
    rows, signature = dataset(Path(launch.get('data_path', a.root / 'large-attention-v1/data')),
                              (launch.get('train_pairs', 60000), 6000, 2000))
    assert signature == launch.get('manifest', MANIFEST)
    cache = FrozenCache(a.root, launch.get('expansion_cache'))
    checkpoint = torch.load(a.sweep / 'trials' / a.trial / 'best.pt', weights_only=True, map_location='cpu')
    head = make_head(model_config=checkpoint['config']['model']).eval()
    head.load_state_dict(checkpoint['head'])
    zs, ys = [], []
    with torch.inference_mode():
        for start in range(0, 2000, 8):
            z, y = pair_logits(head, cache, rows['test'][start:start + 8])
            zs.append(z); ys.append(y)
    z, y = torch.cat(zs), torch.cat(ys)
    assert torch.isfinite(z).all()
    report = dict(selected_trial=a.trial, selected_step=checkpoint['step'], pairs=len(y),
        loss=float(F.binary_cross_entropy_with_logits(z, y)),
        accuracy=float(torch.where(z == 0, .5, ((z > 0) == y).float()).mean()), manifest=signature)
    predictions(a.sweep / 'test.jsonl', rows['test'], z, signature)
    atomic_json(a.sweep / 'test-report.json', report)
    from train_frozen_sweep import Metrics
    tracker = Metrics(a.sweep / 'trials' / a.trial, checkpoint['config'], online=True)
    tracker.log('test', checkpoint['step'], {f'test/{k}': report[k] for k in ('loss', 'accuracy', 'pairs')})
    tracker.finish('complete', report)


if __name__ == '__main__':
    main()
