"""Rerun public references on Pick-a-Pic, including our predeclared clean subset."""
import argparse
import json
import time
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F

from benchmark_metrics import interval, key, pick_value
from pretrained_geometry import ImageReward, PickScore, digest


@torch.inference_mode()
def run(root, name):
    out = root / 'official-benchmarks'
    cases = [c for c in json.loads((out / 'cases.json').read_text()) if c['dataset'] == 'pickapic']
    path = out / (name + '-pick-scores.jsonl')
    model = (PickScore if name == 'pickscore' else ImageReward)(root / 'pretrained-geometry')
    model.model.eval().requires_grad_(False)
    jobs = {key(c['model_prompt'], p): (c['prompt'], p) for c in cases for p in c['images']}
    saved = {}
    if path.exists():
        for line in path.read_text().splitlines():
            r = json.loads(line)
            assert r['key'] not in saved
            saved[r['key']] = r['score']
    provenance = dict(checkpoint_sha256=digest(model.weights), cases_sha256=digest(out / 'cases.json'),
                      implementation_sha256=digest(Path(__file__)), precision='float32', model=name,
                      subset='All 500 validation_unique and 500 test_unique pairs; also report fixed clean subsets')
    pp = out / (name + '-pick-protocol.json')
    if pp.exists():
        assert json.loads(pp.read_text()) == provenance
    pp.write_text(json.dumps(provenance, indent=2) + '\n')
    pending = [(k, v) for k, v in jobs.items() if k not in saved]
    started = time.monotonic()
    with path.open('a') as stream:
        for start in range(0, len(pending), 4):
            batch = pending[start:start + 4]
            prompts = [v[0] for _, v in batch]
            pictures = []
            for _, (_, image_path) in batch:
                with Image.open(out / image_path) as im:
                    pictures.append(im.convert('RGB'))
            if name == 'pickscore':
                inputs = model.processor(images=pictures, return_tensors='pt')
                text = model.processor(text=prompts, padding=True, truncation=True, max_length=77, return_tensors='pt')
                v = F.normalize(model.model.get_image_features(**inputs).float(), dim=-1)
                t = F.normalize(model.model.get_text_features(**text).float(), dim=-1)
                scores = model.model.logit_scale.exp() * (v * t).sum(-1)
            else:
                px = torch.stack([model.model.preprocess(im) for im in pictures])
                text = model.model.blip.tokenizer(prompts, padding='max_length', truncation=True,
                                                  max_length=35, return_tensors='pt')
                scores = model.model.score_gard(text.input_ids, text.attention_mask, px).flatten()
            assert torch.isfinite(scores).all()
            for (k, _), value in zip(batch, scores):
                saved[k] = float(value)
                stream.write(json.dumps(dict(key=k, score=float(value))) + '\n')
            stream.flush()
            if (start + len(batch)) % 64 == 0 or start + len(batch) == len(pending):
                progress = dict(model=name, done=len(saved), total=len(jobs), seconds=time.monotonic() - started)
                (out / (name + '-pick-progress.json')).write_text(json.dumps(progress))
                print('REFERENCE_PROGRESS', json.dumps(progress), flush=True)
    assert set(saved) == set(jobs)
    report = {}
    ours_records = [json.loads(s) for s in (out / 'scores.jsonl').read_text().splitlines()]
    ours = {r['key']: r['attention'] for r in ours_records}
    for subset in ('full', 'clean'):
        val = [c for c in cases if c['split'] == 'validation' and (subset == 'full' or not c['overlap'])]
        test = [c for c in cases if c['split'] == 'test' and (subset == 'full' or not c['overlap'])]
        thresholds = [i / 10 for i in range(11)]
        def score(case, threshold, predictions):
            return pick_value([predictions[key(case['model_prompt'], p)] for p in case['images']], case['label_0'], threshold)
        validation_scores = [float(np.mean([score(c, t, saved) for c in val])) for t in thresholds]
        threshold = thresholds[int(np.argmax(validation_scores))]
        values = [score(c, threshold, saved) for c in test]
        our_threshold = thresholds[int(np.argmax([np.mean([score(c, t, ours) for c in val]) for t in thresholds]))]
        our_values = [score(c, our_threshold, ours) for c in test]
        delta = np.asarray(our_values) - values
        report[subset] = dict(accuracy=float(np.mean(values)), ci95=interval(test, values),
                             validation_count=len(val), test_count=len(test), threshold=threshold,
                             validation_accuracy_grid=validation_scores,
                             our_accuracy=float(np.mean(our_values)), our_threshold=our_threshold,
                             ours_minus_reference=float(delta.mean()), paired_difference_ci95=interval(test, delta))
    (out / (name + '-pick-report.json')).write_text(json.dumps(report, indent=2) + '\n')
    (out / (name + '-pick-success')).touch()
    print('REFERENCE_RESULTS', name, json.dumps(report), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, default=Path('/opt/siglip-attention'))
    parser.add_argument('--model', choices=['pickscore', 'imagereward'], required=True)
    args = parser.parse_args()
    torch.set_num_threads(2)
    run(args.root, args.model)
