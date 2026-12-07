"""Select cached SDXL-family images, extract PickScore gradients, and compare ranks.

No diffusion model is loaded. Selection uses generator metadata, not preferences.
"""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import unicodedata

import numpy as np
import torch

from .config import Config, write_json
from .spectrum import capture, eigensystem


def read_rows(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def prompt_key(text):
    return ' '.join(unicodedata.normalize('NFKC', text).split()).casefold()


def select(manifest, output, count=2048, prefix='stable-diffusion-xl'):
    candidates = {}
    for row in read_rows(manifest):
        if len(row['images']) != len(row['generators']):
            raise ValueError('Images and generator labels must have matching lengths')
        key = prompt_key(row['prompt'])
        if not key:
            continue
        for image, generator in zip(row['images'], row['generators']):
            if not generator.startswith(prefix):
                continue
            candidate = {'prompt': row['prompt'], 'prompt_key': key,
                         'image': image + '.jpg', 'generator': generator}
            # Pick one image deterministically per prompt, without preference labels.
            if key not in candidates or hashlib.sha256(image.encode()).digest() < candidates[key][0]:
                candidates[key] = (hashlib.sha256(image.encode()).digest(), candidate)
    ordered = sorted((v[1] for v in candidates.values()),
                     key=lambda r: hashlib.sha256(('329-cached-sdxl:' + r['prompt_key']).encode()).digest())
    chosen, seen = [], set()
    for row in ordered:
        if row['image'] in seen:
            continue
        seen.add(row['image'])
        i = len(chosen)
        chosen.append(dict(row, prompt_id=i, split='heldout' if i % 4 == 0 else 'fit'))
        if len(chosen) == count:
            break
    if len(chosen) != count:
        raise ValueError(f'Only {len(chosen)} distinct eligible prompts/images; requested {count}')
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(''.join(json.dumps(r) + '\n' for r in chosen))
    write_json(output.with_suffix('.provenance.json'), {
        'source_manifest_sha256': digest(manifest), 'selected_manifest_sha256': digest(output),
        'selection': 'One deterministic image per normalized prompt; distinct image hashes; no preference-label filtering.',
        'generator_prefix': prefix, 'images': len(chosen),
        'generator_counts': dict(Counter(r['generator'] for r in chosen)),
        'limitation': 'Generator labels identify dataset models, not necessarily SDXL 1.0.',
    })
    print(f'Selected {len(chosen)} distinct prompts/images', flush=True)


def validate(rows):
    for field in ('image', 'prompt_id'):
        if len({r[field] for r in rows}) != len(rows):
            raise ValueError(f'Duplicate {field}')
    if len({prompt_key(r['prompt']) for r in rows}) != len(rows):
        raise ValueError('Use one image per normalized prompt')
    if any(r['split'] not in ('fit', 'heldout') for r in rows):
        raise ValueError('Every row requires split=fit or heldout')


def extract(manifest, images, output, batch=8):
    from huggingface_hub import HfApi
    from PIL import Image
    from .models import PickScoreFeatures, require_cuda

    rows = read_rows(manifest)
    validate(rows)
    root = Path(output)
    root.mkdir(parents=True, exist_ok=True)
    if (root / 'gradients.npy').exists():
        raise ValueError('Use a fresh output directory; existing gradients will not be overwritten')
    cfg = Config(pickscore_revision='a4e4367c6dfa7288a00c550414478f865b875800')
    require_cuda(cfg)
    cfg.processor_revision = HfApi().model_info(cfg.pickscore_processor).sha
    model = PickScoreFeatures(cfg)
    d = model.model.config.vision_config.hidden_size
    gradients = np.lib.format.open_memmap(root / 'gradients.npy', mode='w+',
                                        dtype=np.float32, shape=(len(rows), d))
    (root / 'anchors.jsonl').write_text(Path(manifest).read_text())
    write_json(root / 'protocol.json', {
        'anchor_manifest_sha256': digest(manifest), 'model': cfg.pickscore_model,
        'model_revision': cfg.pickscore_revision, 'processor': cfg.pickscore_processor,
        'processor_revision': cfg.processor_revision,
        'coordinates': 'Post-layernorm CLS before visual projection and L2 normalization',
        'preprocess': 'Official CLIPProcessor RGB/PIL resize and center crop',
        'matrix': 'Uncentered mean of raw scalar-score gradient outer products',
        'population': 'Cached dataset SDXL-family images; no original-student component',
        'gradient_dtype': 'float32', 'accumulation_dtype': 'float64',
        'generator_counts': dict(Counter(r.get('generator', 'unknown') for r in rows)),
    })
    for start in range(0, len(rows), batch):
        subset = rows[start:start + batch]
        rgb = []
        for row in subset:
            with Image.open(Path(images) / row['image']) as image:
                rgb.append(image.convert('RGB'))
        with torch.no_grad():
            pixels = model.processor(images=rgb, return_tensors='pt')['pixel_values'].to('cuda')
            features = model.model.vision_model(pixel_values=pixels).pooler_output
            text = model.encode_text([r['prompt'] for r in subset])
        g = model.gradients(features, text)
        if not torch.isfinite(g).all():
            raise FloatingPointError('Non-finite PickScore gradients')
        gradients[start:start + len(subset)] = g.cpu().numpy()
        gradients.flush()
        done = start + len(subset)
        write_json(root / 'progress.json', {'done': done, 'total': len(rows), 'complete': done == len(rows)})
        print(f'GRADIENTS {done}/{len(rows)}', flush=True)


def analyze(output):
    root = Path(output)
    rows = read_rows(root / 'anchors.jsonl')
    validate(rows)
    progress = json.loads((root / 'progress.json').read_text())
    protocol = json.loads((root / 'protocol.json').read_text())
    if not progress['complete'] or progress['done'] != len(rows):
        raise ValueError('Gradient extraction is incomplete')
    if protocol['anchor_manifest_sha256'] != digest(root / 'anchors.jsonl'):
        raise ValueError('Anchor manifest changed after gradient extraction')
    g = np.load(root / 'gradients.npy').astype(np.float64)[:, None, :]
    if len(g) != len(rows) or not np.isfinite(g).all():
        raise ValueError('Invalid gradients')
    heldout = np.array([r['split'] == 'heldout' for r in rows])
    if (~heldout).sum() < 128 or heldout.sum() < 8:
        raise ValueError('Need at least 128 fit prompts and 8 held-out prompts')
    h_all, ev_all, _ = eigensystem(g)
    h_fit, ev_fit, basis = eigensystem(g[~heldout])
    if (ev_fit > ev_fit[0] * 1e-10).sum() < 128:
        raise ValueError('Fit matrix has fewer than 128 nonzero directions')
    report = {
        'status': 'complete', 'population': protocol['population'], 'dimension': g.shape[-1],
        'images': len(rows), 'fit_prompts': int((~heldout).sum()), 'heldout_prompts': int(heldout.sum()),
        'all_eigenvalues': ev_all.tolist(), 'fit_eigenvalues': ev_fit.tolist(),
        'all_anchor_energy': {str(k): float(ev_all[:k].sum() / ev_all.sum()) for k in (64, 128)},
        'fit_anchor_energy': {str(k): float(ev_fit[:k].sum() / ev_fit.sum()) for k in (64, 128)},
        'heldout': capture(g[heldout], basis), 'fit_size_sensitivity': [],
        'ci_scope': '95% prompt-bootstrap intervals conditional on the fitted basis; excludes basis-fitting uncertainty.',
        'limitations': 'Observed dataset images and generator labels; not the exact SDXL 1.0/SD1.5 mixture. Gradient energy is not preference accuracy.',
    }
    for n in (256, 512, 1024):
        if n < (~heldout).sum():
            _, ev, u = eigensystem(g[~heldout][:n])
            if (ev > ev[0] * 1e-10).sum() >= 128:
                report['fit_size_sensitivity'].append({'fit_prompts': n, 'heldout': capture(g[heldout], u)})
    for name, value in [('H_all', h_all), ('H_fit', h_fit), ('U_fit_128', basis[:, :128])]:
        np.save(root / (name + '.npy'), value)
    write_json(root / 'spectrum-report.json', report)
    print(json.dumps({k: v for k, v in report.items() if 'eigenvalues' not in k}), flush=True)
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage', choices=['select', 'extract', 'analyze'])
    p.add_argument('--manifest', type=Path)
    p.add_argument('--images', type=Path)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--count', type=int, default=2048)
    p.add_argument('--generator-prefix', default='stable-diffusion-xl')
    p.add_argument('--batch', type=int, default=8)
    a = p.parse_args()
    if a.count < 1 or a.batch < 1:
        p.error('--count and --batch must be positive')
    if a.stage in ('select', 'extract') and a.manifest is None:
        p.error('--manifest is required for select and extract')
    if a.stage == 'select':
        select(a.manifest, a.output, a.count, a.generator_prefix)
    elif a.stage == 'extract':
        if a.images is None:
            p.error('--images is required for extract')
        extract(a.manifest, a.images, a.output, a.batch)
    else:
        analyze(a.output)


if __name__ == '__main__':
    main()
