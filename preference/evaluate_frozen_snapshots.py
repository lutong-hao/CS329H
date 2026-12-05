"""Score pinned training checkpoints on validation without touching live runs."""
import argparse
import hashlib
import json
from pathlib import Path
import time

import torch
import torch.nn.functional as F

from common import dataset
from frozen_sweep_common import FrozenCache, atomic_json, make_head


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, default=Path('/opt/siglip-attention'))
    parser.add_argument('--sweep', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    launch = json.loads((args.sweep / 'sweep.json').read_text())
    pinned = json.loads((args.out / 'snapshots.json').read_text())
    splits, signature = dataset(Path(launch['data_path']), (launch['train_pairs'], 6000, 2000))
    assert signature == launch['manifest']
    rows = splits['validation']
    del splits
    # Validation is unchanged from the parent dataset and uses its frozen cache.
    cache = FrozenCache(args.root)
    cache.validate_coverage(rows)
    models, scores, results = {}, {}, {}
    for name, snapshot in pinned['trials'].items():
        path = Path(snapshot['path'])
        checkpoint = torch.load(path, weights_only=True, map_location='cpu', mmap=True)
        config = checkpoint['config']
        assert config['manifest'] == signature and config['name'] == name
        head = make_head(model_config=config['model']).eval()
        head.load_state_dict(checkpoint['head'])
        assert sum(p.numel() for p in head.parameters()) == config['parameters'] == 9925378
        models[name], scores[name] = head, []
        results[name] = dict(step=checkpoint['step'], epoch=checkpoint['step'] / 2813,
            checkpoint=str(path), learning_rate=config['learning_rate'],
            dropout=config['dropout'], weight_decay=config['weight_decay'],
            previous_validation=checkpoint['history'][-1] if checkpoint['history'] else None)
        del checkpoint
    atomic_json(args.out / 'progress.json', dict(pairs_done=0, pairs_total=len(rows), trials=results))
    labels = []
    started = time.monotonic()
    with torch.inference_mode():
        for start in range(0, len(rows), 8):
            batch_rows = rows[start:start + 8]
            batch = cache.batch(batch_rows)
            labels.append(torch.tensor([r['label'] for r in batch_rows], dtype=torch.float32))
            with torch.autocast('cpu', dtype=torch.bfloat16):
                for name, head in models.items():
                    left, right = head(*batch).chunk(2)
                    scores[name].append(left - right)
            if (start + len(batch_rows)) % 400 == 0:
                progress = dict(pairs_done=start + len(batch_rows), pairs_total=len(rows),
                    elapsed_seconds=time.monotonic() - started, trials=results)
                atomic_json(args.out / 'progress.json', progress)
                print(json.dumps({k: v for k, v in progress.items() if k != 'trials'}), flush=True)
    y = torch.cat(labels)
    for name, parts in scores.items():
        z = torch.cat(parts)
        assert z.shape == y.shape == (6000,) and torch.isfinite(z).all()
        results[name].update(validation_accuracy=float(torch.where(z == 0, .5, ((z > 0) == y).float()).mean()),
            validation_loss=float(F.binary_cross_entropy_with_logits(z, y)),
            correct=int((((z > 0) == y) & (z != 0)).sum()), tied_logits=int((z == 0).sum()), pairs=len(y))
        digest = hashlib.sha256()
        with Path(results[name]['checkpoint']).open('rb') as handle:
            for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b''):
                digest.update(chunk)
        results[name]['checkpoint_sha256'] = digest.hexdigest()
        predictions = [dict(validation_index=i, logit=float(logit), label=int(label))
                       for i, (logit, label) in enumerate(zip(z, y))]
        atomic_json(args.out / f'{name}-predictions.json', predictions)
    report = dict(completed_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        captured_utc=pinned['captured_utc'], manifest=signature, split='validation',
        pairs=6000, microbatch=8, threads=2, eval_mode=True, precision='CPU BF16 forward',
        seconds=time.monotonic() - started, test_evaluated=False, trials=results)
    atomic_json(args.out / 'report.json', report)
    print(json.dumps(report), flush=True)


if __name__ == '__main__':
    main()
