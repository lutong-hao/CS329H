"""Evaluate the fixed attention checkpoint and native SigLIP on released tests.

Match the training pipeline: BF16 frozen encoders, FP16 cached feature rounding,
FP32 normalization, and BF16 head autocast. No weights are updated.
"""
import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps
import torch
from torch.nn import functional as F
from transformers import AutoModel, AutoProcessor

from attention import AttentionReward, CONFIG
from benchmark_metrics import key, summarize
from siglip import REV


def digest(path):
    h = hashlib.sha256()
    with open(path, 'rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def write(path, value):
    stage = path.with_suffix('.tmp')
    stage.write_text(json.dumps(value, indent=2) + '\n')
    stage.replace(path)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, default=Path('/opt/siglip-attention'))
    parser.add_argument('--batch', type=int, default=16)
    parser.add_argument('--threads', type=int, default=4)
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    root, out = args.root, args.root / 'official-benchmarks'
    assert (out / 'data-complete').exists()
    assert 'amx_bf16' in Path('/proc/cpuinfo').read_text(), 'Use the original BF16 extraction configuration'
    checkpoint_path = root / 'geometry-analysis/source-best.pt'
    checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=True)
    assert checkpoint['revision'] == REV and checkpoint['settings']['config'] == CONFIG
    head = AttentionReward().eval().requires_grad_(False)
    head.load_state_dict(checkpoint['head'], strict=True)
    cache = root / 'attention-cache'
    index = json.loads((cache / 'index.json').read_text())
    assert index['manifest'] == checkpoint['manifest'] and index['revision'] == REV
    old = {name: np.load(cache / (name + '.npy'), mmap_mode='r') for name in
           ('image', 'image_pooled', 'image_done', 'text', 'text_pooled', 'text_done', 'mask')}
    text_ids = {v: i for i, v in enumerate(index['texts'])}
    image_ids = {v: i for i, v in enumerate(index['images'])}
    scale = json.loads((cache / 'scale.json').read_text())['native_scale']

    def head_scores(text, mask, visual, tp, vp):
        native = scale * (tp.float() * vp.float()).sum(-1)
        with torch.autocast('cpu', dtype=torch.bfloat16):
            scores = head(text.float(), mask.bool(), visual.float(), native)
        return scores.float(), native.float()

    def take(kind, ids):
        return torch.from_numpy(np.array(old[kind][ids], copy=True))

    # Reproduce the saved checkpoint's selection metric from the untouched cache.
    manifest_path = root / 'overnight-data/manifest.jsonl'
    assert digest(manifest_path) == checkpoint['manifest']
    validation = [json.loads(line) for line in manifest_path.read_text().splitlines()
                  if json.loads(line)['split'] == 'validation']
    logits, targets = [], []
    for start in range(0, len(validation), 8):
        rows = validation[start:start + 8]
        tids = [text_ids[r['prompt']] for r in rows] * 2
        vids = [image_ids[r['images'][j]] for j in (0, 1) for r in rows]
        assert old['image_done'][vids].all() and old['text_done'][tids].all()
        scores, _ = head_scores(take('text', tids), take('mask', tids), take('image', vids),
                                take('text_pooled', tids), take('image_pooled', vids))
        a, b = scores.chunk(2)
        logits.append(a - b)
        targets.extend(r['label'] for r in rows)
    z, y = torch.cat(logits), torch.tensor(targets, dtype=torch.float32)
    accuracy = float(torch.where(z == 0, .5, ((z > 0) == y).float()).mean())
    loss = float(F.binary_cross_entropy_with_logits(z, y))
    reference = checkpoint['metrics']
    assert abs(accuracy - reference['validation_accuracy']) <= 2 / len(validation)
    assert abs(loss - reference['validation_loss']) < .001
    print('CHECKPOINT_REPRODUCED', json.dumps(dict(accuracy=accuracy, loss=loss, saved=reference)), flush=True)

    cases = json.loads((out / 'cases.json').read_text())
    images = json.loads((out / 'image-info.json').read_text())
    if args.smoke:
        cases = sum(([c for c in cases if (c['dataset'], c['split']) == split][:2]
                     for split in [('pickapic', 'validation'), ('pickapic', 'test'),
                                   ('imagereward', 'test'), ('hpdv2', 'test')]), [])
    jobs = {}
    for c in cases:
        for path in c['images']:
            jobs.setdefault(key(c['model_prompt'], path), dict(prompt=c['model_prompt'], path=path,
                                                              dataset=c['dataset'], split=c['split']))
    prefix = 'smoke-' if args.smoke else ''
    score_path = out / (prefix + 'scores.jsonl')
    protocol_path = out / (prefix + 'protocol.json')
    provenance = dict(checkpoint_sha256=digest(checkpoint_path), checkpoint_metrics=reference,
                      cases_sha256=digest(out / 'cases.json'), backbone_revision=REV,
                      trained_head_parameters=sum(p.numel() for p in head.parameters()),
                      feature_precision='BF16 encoders; FP32 normalized pooled embeddings rounded to FP16; FP16 tokens; BF16 head autocast',
                      existing_cache_manifest=index['manifest'], inference_only=True,
                      checkpoint_validation_reproduced=dict(accuracy=accuracy, loss=loss),
                      implementation_sha256=digest(Path(__file__)), batch_size=args.batch)
    if protocol_path.exists():
        previous = json.loads(protocol_path.read_text())
        for field in ('checkpoint_sha256', 'cases_sha256', 'backbone_revision', 'feature_precision', 'implementation_sha256'):
            assert previous[field] == provenance[field], f'Resume mismatch: {field}'
    write(protocol_path, provenance)
    completed = {}
    if score_path.exists():
        for line in score_path.read_text().splitlines():
            row = json.loads(line)
            assert row['key'] not in completed
            completed[row['key']] = row
    pending = [(k, job) for k, job in jobs.items() if k not in completed]
    model = AutoModel.from_pretrained(root / 'model', local_files_only=True).eval().requires_grad_(False)
    provenance['backbone_parameters'] = sum(p.numel() for p in model.parameters())
    provenance['total_inference_parameters'] = provenance['backbone_parameters'] + provenance['trained_head_parameters']
    model.to(torch.bfloat16)
    assert float(model.logit_scale.exp().float()) == scale
    processor = AutoProcessor.from_pretrained(root / 'model', local_files_only=True)
    write(protocol_path, provenance)
    text_cache = {}
    started, reused = time.monotonic(), 0
    with score_path.open('a') as stream:
        for start in range(0, len(pending), args.batch):
            group = pending[start:start + args.batch]
            missing_text = sorted({job['prompt'] for _, job in group if job['prompt'] not in text_cache})
            fresh_text = []
            for prompt in missing_text:
                idx = text_ids.get(prompt)
                if idx is not None and old['text_done'][idx]:
                    text_cache[prompt] = (take('text', idx), take('mask', idx), take('text_pooled', idx))
                else:
                    fresh_text.append(prompt)
            if fresh_text:
                inputs = processor(text=fresh_text, padding='max_length', truncation=True, max_length=64,
                                   return_attention_mask=True, return_tensors='pt')
                encoded = model.text_model(input_ids=inputs['input_ids'])
                tokens = encoded.last_hidden_state.float().half()
                pooled = F.normalize(encoded.pooler_output.float(), dim=-1).half()
                for i, prompt in enumerate(fresh_text):
                    text_cache[prompt] = (tokens[i].clone(), inputs['attention_mask'][i].clone(), pooled[i].clone())
            visual, vp = [None] * len(group), [None] * len(group)
            fresh_images = []
            for i, (_, job) in enumerate(group):
                idx = image_ids.get(images[job['path']]['pixel_hash'])
                if idx is not None and old['image_done'][idx]:
                    visual[i], vp[i] = take('image', idx), take('image_pooled', idx)
                    reused += 1
                else:
                    fresh_images.append(i)
            if fresh_images:
                pictures = []
                for i in fresh_images:
                    with Image.open(out / group[i][1]['path']) as im:
                        pictures.append(ImageOps.exif_transpose(im).convert('RGB'))
                px = processor(images=pictures, return_tensors='pt')['pixel_values'].bfloat16()
                encoded = model.vision_model(pixel_values=px)
                tokens = encoded.last_hidden_state.float().half()
                pooled = F.normalize(encoded.pooler_output.float(), dim=-1).half()
                for j, i in enumerate(fresh_images):
                    visual[i], vp[i] = tokens[j], pooled[j]
            texts, masks, tp = zip(*(text_cache[job['prompt']] for _, job in group))
            scores, native = head_scores(torch.stack(texts), torch.stack(masks), torch.stack(visual),
                                         torch.stack(tp), torch.stack(vp))
            assert torch.isfinite(scores).all() and torch.isfinite(native).all()
            for i, (k, job) in enumerate(group):
                row = dict(key=k, attention=float(scores[i]), native=float(native[i]), **job)
                stream.write(json.dumps(row) + '\n')
                completed[k] = row
            stream.flush()
            elapsed = time.monotonic() - started
            done = start + len(group)
            status = dict(done=len(completed), total=len(jobs), newly_scored=done,
                          reused_image_presentations=reused, seconds=elapsed,
                          images_per_second=done / elapsed, current_dataset=group[-1][1]['dataset'])
            write(out / (prefix + 'progress.json'), status)
            if done % 128 < args.batch or done == len(pending):
                os.fsync(stream.fileno())
                print('BENCHMARK_PROGRESS', json.dumps(status), flush=True)
    assert set(completed) == set(jobs)
    if not args.smoke:
        report = summarize(out)
        print('BENCHMARK_RESULTS', json.dumps(report), flush=True)
    (out / (prefix + 'success')).touch()
    print('BENCHMARK_COMPLETE', prefix or 'full', flush=True)


if __name__ == '__main__':
    main()
