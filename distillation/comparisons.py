"""Cached teacher image pairs: data selection and train/held-out geometry."""
import base64
from collections import Counter
import hashlib
import io
import json
from pathlib import Path
import unicodedata

import numpy as np

from .config import fingerprint, protocol, write_json

DATASET = 'liuhuohuo2/pick-a-pic-v2'
REVISION = 'f602d48e244a68f04e9bcb6ca2a9ed5bcb578576'
COLUMNS = ['caption', 'has_label', 'label_0', 'label_1', 'model_0', 'model_1',
           'image_0_uid', 'image_1_uid', 'jpg_0', 'jpg_1']


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def rows(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def normalized(text):
    return ' '.join(unicodedata.normalize('NFKC', text or '').split()).casefold()


def decode(blob):
    from PIL import Image, ImageOps
    if isinstance(blob, str):
        blob = base64.b64decode(blob)
    with Image.open(io.BytesIO(blob)) as im:
        rgb = ImageOps.exif_transpose(im).convert('RGB')
        pixels = hashlib.sha256(str(rgb.size).encode() + rgb.tobytes()).hexdigest()
    return blob, pixels


def data(root, train_pairs, eval_pairs, manifest=None, images=None, seed=329, max_rows=100000,
         allow_unlabeled=False):
    if allow_unlabeled and manifest is None:
        raise ValueError('--allow-unlabeled requires a local --manifest')
    root = Path(root)
    dest = root / 'data'
    dest.mkdir(parents=True, exist_ok=True)
    (dest / 'images').mkdir(exist_ok=True)
    path = dest / 'comparisons.jsonl'
    request = dict(train_pairs=train_pairs, eval_pairs=eval_pairs, seed=seed,
                   manifest_sha256=sha(manifest) if manifest else None,
                   dataset=DATASET if manifest is None else 'local manifest',
                   dataset_revision=REVISION if manifest is None else None,
                   generator_prefix='stable-diffusion-xl', max_rows=max_rows,
                   allow_unlabeled=allow_unlabeled)
    if path.exists():
        saved = json.loads((dest / 'selection.json').read_text())
        saved['request'].setdefault('allow_unlabeled', False)
        if saved['request'] != request or saved['manifest_sha256'] != sha(path):
            raise ValueError('Cached data selection changed; choose a fresh --output directory')
        for row in rows(path):
            for image, checksum in zip(row['images'], row['image_sha256']):
                if sha(dest / image) != checksum:
                    raise ValueError('Cached image changed')
        return path
    if manifest:
        if images is None:
            raise ValueError('--images is required with --manifest')
        local_rows = rows(manifest)
        explicit_splits = any('split' in row for row in local_rows)
        if explicit_splits and any(row.get('split') not in ('train', 'heldout') for row in local_rows):
            raise ValueError('Local manifest splits must be present on every row and be train or heldout')
        stream = iter(local_rows)
    else:
        explicit_splits = False
        from datasets import load_dataset
        stream = iter(load_dataset(DATASET, revision=REVISION, split='train',
                                   streaming=True, columns=COLUMNS).shuffle(seed=seed, buffer_size=32))
    wanted = {'train': train_pairs, 'heldout': eval_pairs}
    counts = Counter()
    seen_prompts, seen_pixels, seen_uids = set(), set(), set()
    selected = []
    scanned = 0
    for raw in stream:
        scanned += 1
        if scanned > max_rows:
            break
        if manifest:
            prompt = raw['prompt']
            generators = raw['generators']
            unlabeled = allow_unlabeled and 'label' in raw and raw['label'] is None
            winner = None if unlabeled else (0 if raw.get('label') == 1 else 1)
            valid = raw.get('label') in (0, 1) or unlabeled
            uids = raw.get('uids', raw['images'])
        else:
            prompt = raw['caption']
            generators = [raw['model_0'], raw['model_1']]
            winner = 0 if raw['label_0'] == 1 else 1
            valid = raw['has_label'] and (raw['label_0'], raw['label_1']) in ((0, 1), (1, 0))
            uids = [raw['image_0_uid'], raw['image_1_uid']]
        key = normalized(prompt)
        image_count = len(raw["images"]) if manifest else 2
        if not valid or not key or key in seen_prompts or image_count < 2 or len(generators) != image_count or (winner is not None and image_count != 2):
            continue
        if not all(isinstance(m, str) and m.startswith('stable-diffusion-xl') for m in generators):
            continue
        if len(uids) != image_count or not all(uids) or len(set(uids)) != image_count or set(uids) & seen_uids:
            continue
        if explicit_splits:
            split = raw['split']
        else:
            split_number = int.from_bytes(hashlib.sha256(f'{seed}:{key}'.encode()).digest()[:8], 'big') / 2**64
            split = 'heldout' if split_number < eval_pairs / (train_pairs + eval_pairs) else 'train'
        if counts[split] >= wanted[split]:
            continue
        try:
            if manifest:
                source_paths = [Path(images) / (name if Path(name).suffix else name + '.jpg') for name in raw['images']]
                blobs = [p.read_bytes() for p in source_paths]
            else:
                blobs = [raw['jpg_0'], raw['jpg_1']]
            decoded = [decode(blob) for blob in blobs]
        except (OSError, ValueError, TypeError):
            continue
        if manifest and 'image_sha256' in raw:
            actual = [hashlib.sha256(blob).hexdigest() for blob, _ in decoded]
            if actual != raw['image_sha256']:
                raise ValueError('Source image checksum differs from local manifest')
        pixels = [item[1] for item in decoded]
        if len(set(pixels)) != len(pixels) or set(pixels) & seen_pixels:
            continue
        image_names, checksums = [], []
        for blob, pixel_id in decoded:
            name = f'images/{pixel_id}.jpg'
            (dest / name).write_bytes(blob)
            image_names.append(name)
            checksums.append(hashlib.sha256(blob).hexdigest())
        item = dict(prompt=prompt, prompt_key=key, images=image_names,
                    image_sha256=checksums, decoded_hashes=pixels, uids=uids,
                    generators=generators, winner=winner, split=split)
        if manifest:
            for field in ('source', 'provenance'):
                if field in raw:
                    item[field] = raw[field]
        selected.append(item)
        seen_prompts.add(key)
        seen_pixels.update(pixels)
        seen_uids.update(uids)
        counts[split] += 1
        if len(selected) % 32 == 0:
            print('DATA', dict(counts), 'scanned', scanned, flush=True)
        if all(counts[k] == wanted[k] for k in wanted):
            break
    if any(counts[k] != wanted[k] for k in wanted):
        raise ValueError(f'Insufficient eligible comparisons within {max_rows} rows: {dict(counts)}; requested {wanted}')
    # Stable train-first order binds the feature bank to prompt indices.
    selected.sort(key=lambda r: (r['split'] != 'train', hashlib.sha256(r['prompt_key'].encode()).hexdigest()))
    for i, row in enumerate(selected):
        row['prompt_id'] = i
    content = ''.join(json.dumps(r) + '\n' for r in selected)
    temporary = path.with_suffix('.tmp')
    temporary.write_text(content)
    write_json(dest / 'selection.json', dict(request=request, scanned_rows=scanned, counts=dict(counts),
        generator_counts=dict(Counter(m for r in selected for m in r['generators'])),
        source_counts=dict(Counter(r.get('source', 'local manifest' if manifest else DATASET) for r in selected)),
        labeled_counts={split: sum(r['split'] == split and r['winner'] is not None for r in selected)
                        for split in wanted},
        split_policy='Preserved explicit source splits' if explicit_splits else 'Seeded normalized-prompt hash',
        source_manifest=str(Path(manifest).resolve()) if manifest else None,
        manifest_sha256=hashlib.sha256(content.encode()).hexdigest(),
        limitations=('Local teacher-image pairs; source provenance is retained per row. Unlabeled pairs have no human preference ground truth.'
                     if manifest else 'Seeded streaming subset of dataset train split, not a uniform sample of the full dataset. Both images must have SDXL-family labels. Disjoint from experiment training, not necessarily reward-model pretraining.')))
    temporary.replace(path)
    return path


def geometry_matrices(g, train_mask, rank=64, anchor_weights=None):
    """Fit U on training comparisons only; each prompt contributes its frozen anchor gradients."""
    from .spectrum import eigensystem
    g = np.asarray(g, dtype=np.float64)
    if g.ndim != 3 or g.shape[1] < 2 or not np.isfinite(g).all():
        raise ValueError('Expected finite [prompts, anchors >= 2, feature_dimension] gradients')
    weights = np.full(g.shape[1], 1 / g.shape[1]) if anchor_weights is None else np.asarray(anchor_weights, dtype=np.float64)
    if weights.shape != (g.shape[1],) or not np.isfinite(weights).all() or (weights <= 0).any() or not np.isclose(weights.sum(), 1):
        raise ValueError('Anchor weights must be positive and sum to one')
    h, values, vectors = eigensystem(g[train_mask] * np.sqrt(weights * g.shape[1])[None, :, None])
    available = int((values > values[0] * 1e-10).sum())
    if available < rank:
        raise ValueError(f'Only {available} nonzero directions; requested {rank}')
    u = vectors[:, :rank].copy()
    projected = g @ u
    hc = np.einsum('nlk,nlj,l->nkj', projected, projected, weights)
    ev, q = np.linalg.eigh(hc)
    roots = (q * np.sqrt(np.maximum(ev, 0))[:, None, :]) @ q.transpose(0, 2, 1)
    return h, values, vectors, u, hc, roots


def preference_agreement(comparisons, scores, train_mask):
    """Report human-label agreement only for pairs with an actual winner."""
    import torch
    labels = torch.tensor([r['winner'] if r['winner'] is not None else -1 for r in comparisons])
    mask = torch.as_tensor(train_mask, dtype=torch.bool)
    margin = scores[:, 0] - scores[:, 1]
    accuracy = torch.where(margin == 0, .5, ((margin > 0) == (labels == 0)).float())
    result = {}
    for split, selected in (('train', mask), ('heldout', ~mask)):
        labeled = selected & (labels >= 0)
        result[f'{split}_labeled_comparisons'] = int(labeled.sum())
        result[f'{split}_pickscore_preference_accuracy'] = float(accuracy[labeled].mean()) if labeled.any() else None
    return result


def build_geometry(cfg):
    import torch
    import time
    from .spectrum import capture
    from PIL import Image, ImageOps
    from .models import PickScoreFeatures, StudentSampler
    from .prepare import sample_seed
    from .prepare import atomic_save, initialize_output

    root = Path(cfg.output)
    manifest = root / 'data/comparisons.jsonl'
    comparisons = rows(manifest)
    if sha(manifest) != cfg.comparison_manifest_sha256:
        raise ValueError('Comparison manifest changed')
    mask = np.array([r['split'] == 'train' for r in comparisons])
    prompts = [r['prompt'] for r in comparisons if r['split'] == 'train']
    initialize_output(cfg, prompts)
    model = PickScoreFeatures(cfg)
    all_features, all_gradients, all_scores = [], [], []
    anchor_features, anchor_gradients = [], []
    student = StudentSampler(cfg) if cfg.geometry_anchors == "balanced" else None
    timings = []
    weights = None
    for i, row in enumerate(comparisons):
        torch.cuda.synchronize()
        started = time.monotonic()
        f = []
        for name in row['images']:
            with Image.open(root / 'data' / name) as im:
                rgb = np.asarray(ImageOps.exif_transpose(im).convert('RGB')).copy()
            pixels = torch.from_numpy(rgb).permute(2, 0, 1)[None].to('cuda').float() / 255
            with torch.no_grad():
                f.append(model.encode_images(pixels))
        with torch.no_grad():
            features = torch.cat(f)
            text = model.encode_text([row['prompt']]).expand(len(f), -1)
            scores = model.score(features, text)
        g = model.gradients(features, text)
        if not torch.isfinite(features).all() or not torch.isfinite(scores).all() or not torch.isfinite(g).all():
            raise FloatingPointError('Non-finite cached comparison features, scores or gradients')
        anchors = features[:cfg.anchors_per_source]
        teacher_count = len(anchors)
        torch.cuda.synchronize()
        teacher_seconds = time.monotonic() - started
        student_started = time.monotonic()
        if student is not None:
            student_count = cfg.student_anchors_per_prompt or teacher_count
            with torch.no_grad():
                conditioning = student.conditioning(row['prompt'])
                originals = [model.encode_images(student.sample(
                    student.noise(sample_seed(cfg.seed, 'original-anchor', i, j)), conditioning))
                    for j in range(student_count)]
                anchors = torch.cat([anchors, *originals])
            weights = np.r_[np.full(teacher_count, .5 / teacher_count), np.full(student_count, .5 / student_count)]
        anchor_features.append(anchors.cpu())
        anchor_gradients.append(model.gradients(anchors, text[:1].expand(len(anchors), -1)).cpu())
        all_features.append(features.cpu())
        all_scores.append(scores.cpu())
        all_gradients.append(g.cpu())
        torch.cuda.synchronize()
        timing = dict(prompt_id=i, teacher_images=len(f), student_anchors=len(anchors)-teacher_count,
                      teacher_seconds=teacher_seconds, student_seconds=time.monotonic()-student_started)
        timings.append(timing)
        write_json(root / 'geometry-timings.json', timings)
        print('GEOMETRY_TIMING', json.dumps(timing), flush=True)
        if (i + 1) % 16 == 0:
            print(f'COMPARISON_GRADIENTS {i + 1}/{len(comparisons)}', flush=True)
    f, scores, gradients = map(torch.stack, (all_features, all_scores, all_gradients))
    h, ev, vectors, u, hc, roots = geometry_matrices(torch.stack(anchor_gradients).numpy(), mask, cfg.rank, weights)
    spec = protocol(cfg, prompts)
    bank = dict(protocol=spec, protocol_hash=fingerprint(spec), H=torch.from_numpy(h),
                U=torch.from_numpy(u).float(), Hc=torch.from_numpy(hc[mask]).float(),
                root=torch.from_numpy(roots[mask]).float(), eigenvalues=torch.from_numpy(ev.copy()),
                gradients=torch.stack(anchor_gradients)[mask], anchor_features=torch.stack(anchor_features)[mask],
                anchor_population=cfg.geometry_anchors, teacher_features=f[mask], teacher_scores=scores[mask])
    atomic_save(bank, root / 'geometry.pt')
    atomic_save(dict(gradients=gradients, anchor_gradients=torch.stack(anchor_gradients), features=f, scores=scores,
                     train_mask=torch.from_numpy(mask), roots=torch.from_numpy(roots).float()),
                root / 'comparison-features.pt')
    available = int((ev > ev[0] * 1e-10).sum())
    ranks = [k for k in (64, 128) if k <= available]
    # capture() reports a paired gain and requires both ranks; retain scalar rank-64 evaluation otherwise.
    heldout = capture(gradients.numpy()[~mask], vectors) if len(ranks) == 2 else None
    held_g = gradients.numpy()[~mask].astype(np.float64)
    retention = float(np.square(held_g @ u).sum() / np.square(held_g).sum())
    agreement = preference_agreement(comparisons, scores, mask)
    selection = json.loads((root / 'data/selection.json').read_text())
    report = dict(rank=cfg.rank, feature_dimension=h.shape[0], train_comparisons=int(mask.sum()),
        heldout_comparisons=int((~mask).sum()), train_gradients=int(mask.sum() * anchor_gradients[0].shape[0]), anchor_population=cfg.geometry_anchors, numerical_rank=available,
        eigenvalues=ev.tolist(), trace_H=float(np.trace(h)), retained_energy=float(ev[:cfg.rank].sum() / ev.sum()),
        heldout_retained_energy=retention, rank_comparison=heldout,
        **agreement,
        data_source=selection['request']['dataset'], source_counts=selection.get('source_counts', {}),
        selection_provenance='data/selection.json', source_provenance='data/comparisons.jsonl',
        comparison_manifest_sha256=cfg.comparison_manifest_sha256,
        coordinates='1280-dimensional post-layernorm CLS before projection/normalization',
        gradient='Scalar PickScore gradient at each image; preference labels do not weight H or the OT targets',
        teacher='All cached teacher images, equally weighted',
        preprocessing=spec['preprocess'],
        limitations='Geometry anchors are separate from teacher targets; only training anchors fit U. Energy is not preference accuracy. Held-out local metrics use frozen teacher/original anchors, never adapted images.')
    write_json(root / 'geometry-report.json', report)
    print('GEOMETRY_READY', json.dumps({k: v for k, v in report.items() if k != 'eigenvalues'}), flush=True)
