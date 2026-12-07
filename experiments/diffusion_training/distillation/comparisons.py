"""Cached teacher image banks and frozen train/held-out reward geometry."""
import base64
from collections import Counter
import errno
import hashlib
import io
import json
import os
from pathlib import Path
import time
import unicodedata

import numpy as np
import torch

from .config import fingerprint, protocol, write_json
from .public_stream import closing_iterator, load_public_stream
from .spectrum import capture, eigensystem

DATASET = 'liuhuohuo2/pick-a-pic-v2'
REVISION = 'f602d48e244a68f04e9bcb6ca2a9ed5bcb578576'
COLUMNS = ['caption', 'has_label', 'label_0', 'label_1', 'model_0', 'model_1',
           'image_0_uid', 'image_1_uid', 'jpg_0', 'jpg_1']


def sha(path):
    checksum = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            checksum.update(chunk)
    return checksum.hexdigest()


def rows(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def teacher_sample_counts(manifest, min_samples=2, max_samples=None):
    """Validate distinct paths and report real teacher counts, never padded counts."""
    if type(min_samples) is not int or min_samples < 2:
        raise ValueError('min_samples must be an integer of at least two')
    if max_samples is not None and (type(max_samples) is not int or max_samples < min_samples):
        raise ValueError('max_samples must be an integer at least min_samples')
    comparisons = rows(manifest)
    counts = []
    for row in comparisons:
        images = row.get('images')
        if not isinstance(images, list) or len(images) < 2 or not all(isinstance(p, str) and p for p in images):
            raise ValueError('Each prompt must provide at least two distinct teacher image paths')
        if len(set(images)) != len(images):
            raise ValueError('Repeated teacher image paths cannot increase the sample count')
        for name in ('generators', 'uids', 'image_sha256'):
            if name in row and (not isinstance(row[name], list) or len(row[name]) != len(images)):
                raise ValueError(f'{name} must have one entry per teacher image')
        if len(images) < min_samples or (max_samples is not None and len(images) > max_samples):
            raise ValueError('Teacher image count outside the requested minimum/capacity')
        counts.append(len(images))
    if not counts:
        raise ValueError('Teacher bank must contain at least one prompt')
    return counts


def teacher_sample_count(manifest):
    """Require a rectangular teacher bank; retain the historical cache contract."""
    counts = set(teacher_sample_counts(manifest))
    if len(counts) != 1:
        raise ValueError('Every prompt must have the same nonzero teacher image count')
    return counts.pop()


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
         allow_unlabeled=False, teacher_samples=None, variable_teacher_samples=False,
         min_teacher_samples=2):
    if allow_unlabeled and manifest is None:
        raise ValueError('--allow-unlabeled requires a local --manifest')
    root = Path(root)
    dest = root / 'data'
    path = dest / 'comparisons.jsonl'
    # A validated selected bank is authoritative on resume. The external source
    # identity is still checked below, but its rows need not be selected again.
    source = path if path.exists() else manifest
    if variable_teacher_samples:
        if manifest is None or not allow_unlabeled:
            raise ValueError('Variable teacher banks require an explicitly unlabeled local manifest')
        available_counts = teacher_sample_counts(source, min_teacher_samples, teacher_samples)
        available_samples = max(available_counts)
    else:
        available_samples = teacher_sample_count(source) if source else 2
    if teacher_samples is None:
        teacher_samples = available_samples
    if (type(teacher_samples) is not int or teacher_samples < 2
            or (not variable_teacher_samples and teacher_samples != available_samples)):
        raise ValueError('teacher_samples must match the distinct image count in the source; public comparisons provide two')
    dest.mkdir(parents=True, exist_ok=True)
    (dest / 'images').mkdir(exist_ok=True)
    request = dict(train_pairs=train_pairs, eval_pairs=eval_pairs, seed=seed,
                   manifest_sha256=sha(manifest) if manifest else None,
                   dataset=DATASET if manifest is None else 'local manifest',
                   dataset_revision=REVISION if manifest is None else None,
                   generator_prefix='stable-diffusion-xl', max_rows=max_rows,
                   allow_unlabeled=allow_unlabeled)
    # Keep the exact request shape for the existing two-image cache protocol.
    if teacher_samples != 2:
        request['teacher_samples'] = teacher_samples
    if variable_teacher_samples:
        request.update(variable_teacher_samples=True, min_teacher_samples=min_teacher_samples)
    if path.exists():
        saved = json.loads((dest / 'selection.json').read_text())
        saved['request'].setdefault('allow_unlabeled', False)
        if saved['request'] != request or saved['manifest_sha256'] != sha(path):
            raise ValueError('Cached data selection changed; choose a fresh --output directory')
        if not variable_teacher_samples and teacher_sample_count(path) != teacher_samples:
            raise ValueError('Cached teacher image count changed')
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
        stream = load_public_stream(DATASET, revision=REVISION, split='train',
                                    columns=COLUMNS, seed=seed, buffer_size=32)
    wanted = {'train': train_pairs, 'heldout': eval_pairs}
    counts = Counter()
    seen_prompts, seen_pixels, seen_uids = set(), set(), set()
    selected = []
    scanned = 0
    with closing_iterator(stream) as stream:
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
                if teacher_samples != 2 and valid and not unlabeled:
                    raise ValueError('Banks with more than two images must be explicitly unlabeled; binary pair labels are ambiguous')
            else:
                prompt = raw['caption']
                generators = [raw['model_0'], raw['model_1']]
                winner = 0 if raw['label_0'] == 1 else 1
                valid = raw['has_label'] and (raw['label_0'], raw['label_1']) in ((0, 1), (1, 0))
                uids = [raw['image_0_uid'], raw['image_1_uid']]
            key = normalized(prompt)
            sample_count = len(raw['images']) if manifest else 2
            valid_count = (min_teacher_samples <= sample_count <= teacher_samples if variable_teacher_samples
                           else sample_count == teacher_samples)
            if not valid or not key or key in seen_prompts or not valid_count or len(generators) != sample_count:
                continue
            if not all(isinstance(m, str) and m.startswith('stable-diffusion-xl') for m in generators):
                continue
            if (len(uids) != sample_count or not all(uids) or len(set(uids)) != sample_count
                    or set(uids) & seen_uids):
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
            if len(set(pixels)) != sample_count or set(pixels) & seen_pixels:
                continue
            image_names, checksums = [], []
            for j, (blob, pixel_id) in enumerate(decoded):
                name = f'images/{pixel_id}.jpg'
                destination = dest / name
                checksum = hashlib.sha256(blob).hexdigest()
                if variable_teacher_samples:
                    if destination.exists():
                        if sha(destination) != checksum:
                            raise ValueError('Existing decoded-image cache has different source bytes')
                    else:
                        try:
                            os.link(source_paths[j], destination)
                        except OSError as exc:
                            if exc.errno not in (errno.EXDEV, errno.EPERM, errno.EACCES,
                                                 errno.ENOTSUP, errno.EOPNOTSUPP):
                                raise
                            destination.write_bytes(blob)
                        if sha(destination) != checksum:
                            raise ValueError('Source image changed during immutable cache import')
                else:
                    destination.write_bytes(blob)
                image_names.append(name)
                checksums.append(checksum)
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


def _anchor_weights(weights, shape):
    weights = np.asarray(weights, dtype=np.float64)
    if (weights.shape != shape or not np.isfinite(weights).all() or (weights < 0).any()
            or not np.allclose(weights.sum(axis=1), 1., rtol=0, atol=1e-12)):
        raise ValueError('Anchor weights must be finite, nonnegative, and sum to one per prompt')
    return weights


def geometry_matrices(g, train_mask, rank=64, weights=None):
    """Fit U on training prompts; optionally use explicit within-prompt weights."""
    g = np.asarray(g, dtype=np.float64)
    train_mask = np.asarray(train_mask)
    if g.ndim != 3 or min(g.shape) < 1 or not np.isfinite(g).all():
        raise ValueError('Expected finite [prompts, anchors, feature_dimension] gradients')
    if train_mask.dtype != np.bool_ or train_mask.shape != (len(g),) or not train_mask.any():
        raise ValueError('Expected a boolean mask with at least one training prompt')
    if type(rank) is not int or rank < 1:
        raise ValueError('rank must be a positive integer')
    if weights is None:
        h, values, vectors = eigensystem(g[train_mask])
    else:
        weights = _anchor_weights(weights, g.shape[:2])
        # Prompt weights remain equal when prompts have different source counts.
        weighted = (g[train_mask] * np.sqrt(weights[train_mask])[..., None]).reshape(-1, g.shape[-1])
        h = weighted.T @ weighted / int(train_mask.sum())
        values, vectors = np.linalg.eigh(h)
        values, vectors = np.maximum(values[::-1], 0), vectors[:, ::-1].copy()
    available = int((values > values[0] * 1e-10).sum())
    if available < rank:
        raise ValueError(f'Only {available} nonzero directions; requested {rank}')
    u = vectors[:, :rank].copy()
    projected = g @ u
    hc = (np.einsum('nlk,nlj->nkj', projected, projected) / g.shape[1] if weights is None
          else np.einsum('nl,nlk,nlj->nkj', weights, projected, projected))
    ev, q = np.linalg.eigh(hc)
    roots = (q * np.sqrt(np.maximum(ev, 0))[:, None, :]) @ q.transpose(0, 2, 1)
    return h, values, vectors, u, hc, roots


def preference_agreement(comparisons, scores, train_mask):
    """Report human-label agreement only for pairs with an actual winner."""
    labels = torch.tensor([r['winner'] if r['winner'] is not None else -1 for r in comparisons])
    if scores.shape[1] != 2 and (labels >= 0).any():
        raise ValueError('Human pair-label agreement requires exactly two teacher scores')
    mask = torch.as_tensor(train_mask, dtype=torch.bool)
    margin = scores[:, 0] - scores[:, 1]
    accuracy = torch.where(margin == 0, .5, ((margin > 0) == (labels == 0)).float())
    result = {}
    for split, selected in (('train', mask), ('heldout', ~mask)):
        labeled = selected & (labels >= 0)
        result[f'{split}_labeled_comparisons'] = int(labeled.sum())
        result[f'{split}_pickscore_preference_accuracy'] = float(accuracy[labeled].mean()) if labeled.any() else None
    return result


def source_reward_separation(teacher_scores, original_scores, train_mask,
                             teacher_counts=None, original_counts=None):
    """Describe cached targets versus original anchors, with equal prompt weight."""
    if original_scores is None:
        return None
    teacher = torch.as_tensor(teacher_scores, dtype=torch.float64)
    original = torch.as_tensor(original_scores, dtype=torch.float64)
    mask = torch.as_tensor(train_mask, dtype=torch.bool)
    if (teacher.ndim != 2 or original.ndim != 2 or teacher.shape[0] != original.shape[0]
            or mask.shape != (teacher.shape[0],) or not teacher.shape[1] or not original.shape[1]
            or not torch.isfinite(teacher).all() or not torch.isfinite(original).all()):
        raise ValueError('Expected finite teacher/original scores by prompt and a matching split mask')
    def means(values, counts):
        if counts is None:
            return values.mean(1)
        counts = torch.as_tensor(counts)
        if (counts.shape != (len(values),) or counts.dtype not in (torch.int32, torch.int64)
                or (counts < 1).any() or (counts > values.shape[1]).any()):
            raise ValueError('Score counts must identify nonempty valid samples for each prompt')
        valid = torch.arange(values.shape[1])[None, :] < counts[:, None]
        return (values * valid).sum(1) / counts
    teacher_mean, original_mean = means(teacher, teacher_counts), means(original, original_counts)
    gap = teacher_mean - original_mean
    result = {'interpretation': 'Descriptive source-bank PickScore separation, not an adapted-model gain. '
              'Valid public target images are equally weighted; original anchors use different image samples.'}
    for split, selected in (('train', mask), ('heldout', ~mask)):
        result[split] = dict(prompts=int(selected.sum()),
            teacher_pickscore_mean=float(teacher_mean[selected].mean()) if selected.any() else None,
            original_pickscore_mean=float(original_mean[selected].mean()) if selected.any() else None,
            teacher_minus_original_mean=float(gap[selected].mean()) if selected.any() else None,
            positive_prompt_gap_fraction=float((gap[selected] > 0).double().mean()) if selected.any() else None)
    return result


def assemble_anchor_gradients(teacher_gradients, original_gradients=None, anchors_per_source=None):
    """Keep teacher targets separate; balance geometry using equal source counts."""
    teacher = torch.as_tensor(teacher_gradients)
    if teacher.ndim != 3 or not torch.isfinite(teacher).all():
        raise ValueError('Expected finite teacher gradients [prompts, samples, dimension]')
    if original_gradients is None:
        return teacher
    original = torch.as_tensor(original_gradients)
    count = anchors_per_source
    if type(count) is not int or count < 1 or count > teacher.shape[1]:
        raise ValueError('Balanced geometry needs anchors_per_source distinct teacher images')
    if original.shape != (teacher.shape[0], count, teacher.shape[2]) or not torch.isfinite(original).all():
        raise ValueError('Balanced geometry needs the same finite original-student anchor count for every prompt')
    return torch.cat((teacher[:, :count], original), dim=1)


def assemble_balanced_fill_gradients(teacher_gradients, original_gradients, teacher_counts, total=64):
    """Pack actual anchors, with exactly half the metric mass from each source."""
    teacher = torch.as_tensor(teacher_gradients)
    original = torch.as_tensor(original_gradients)
    counts = torch.as_tensor(teacher_counts)
    if (teacher.ndim != 3 or original.ndim != 3 or teacher.shape[0] != original.shape[0]
            or teacher.shape[-1] != original.shape[-1] or not torch.isfinite(teacher).all()
            or not torch.isfinite(original).all() or type(total) is not int or total < 2
            or counts.shape != (len(teacher),) or counts.dtype not in (torch.int32, torch.int64)
            or (counts < 1).any() or (counts >= total).any() or (counts > teacher.shape[1]).any()
            or ((total - counts) > original.shape[1]).any()):
        raise ValueError('Balanced-fill geometry requires valid teacher counts and finite source banks')
    anchors = torch.stack([torch.cat((teacher[i, :int(m)], original[i, :total-int(m)]))
                           for i, m in enumerate(counts)])
    weights = torch.stack([torch.cat((torch.full((int(m),), .5 / int(m), dtype=torch.float64),
                          torch.full((total-int(m),), .5 / (total-int(m)), dtype=torch.float64)))
                           for m in counts])
    return anchors, weights


def conditional_geometry_diagnostics(gradients, u, hc, train_mask, weights=None):
    """Describe the measured Hc spectrum; never replace or regularize the metric."""
    gradients = np.asarray(gradients, dtype=np.float64)
    hc = np.asarray(hc, dtype=np.float64)
    projected = gradients @ np.asarray(u, dtype=np.float64)
    # SVD on the small anchor matrix avoids numerical null-eigenvalue noise.
    if weights is None:
        values = np.square(np.linalg.svd(projected, compute_uv=False)) / gradients.shape[1]
    else:
        weights = _anchor_weights(weights, gradients.shape[:2])
        values = np.square(np.linalg.svd(projected * np.sqrt(weights)[..., None], compute_uv=False))
    threshold = values[:, :1] * 1e-10
    ranks = (values > threshold).sum(axis=1)
    totals = values.sum(axis=1)
    probabilities = np.divide(values, totals[:, None], out=np.zeros_like(values), where=totals[:, None] > 0)
    logs = np.zeros_like(probabilities)
    np.log(probabilities, out=logs, where=probabilities > 0)
    effective = np.where(totals > 0, np.exp(-(probabilities * logs).sum(axis=1)), 0.)
    top_fraction = np.divide(values[:, 0], totals, out=np.zeros_like(totals), where=totals > 0)
    result = dict(anchors_per_prompt=gradients.shape[1],
                  rank_upper_bound=min(gradients.shape[1], hc.shape[-1]),
                  numerical_rank_relative_tolerance=1e-10,
                  effective_rank_definition='exp(entropy(eigenvalues / trace(Hc)))',
                  per_prompt=[dict(prompt_id=i, split='train' if train_mask[i] else 'heldout',
                      rank=int(ranks[i]), effective_rank=float(effective[i]),
                      top_eigenvalue_fraction=float(top_fraction[i]), eigenvalues=values[i].tolist())
                      for i in range(len(values))])
    for split, selected in (('train', np.asarray(train_mask, dtype=bool)),
                            ('heldout', ~np.asarray(train_mask, dtype=bool))):
        result[split] = None if not selected.any() else dict(
            prompts=int(selected.sum()), rank_histogram=dict(Counter(str(x) for x in ranks[selected])),
            effective_rank_min=float(effective[selected].min()),
            effective_rank_median=float(np.median(effective[selected])),
            effective_rank_max=float(effective[selected].max()),
            mean_eigenvalues=values[selected].mean(axis=0).tolist(),
            median_top_eigenvalue_fraction=float(np.median(top_fraction[selected])))
    return result


def _tensor_checksum(image):
    image = image.detach().cpu().contiguous()
    descriptor = f'{image.dtype}:{tuple(image.shape)}:'.encode()
    return hashlib.sha256(descriptor + image.numpy().tobytes()).hexdigest()


def _padded_bank(values, capacity=None):
    """Zero padding is storage only; consumers must slice by the saved counts."""
    capacity = max(len(value) for value in values) if capacity is None else capacity
    if any(len(value) > capacity for value in values):
        raise ValueError('Bank capacity is smaller than its actual sample count')
    result = values[0].new_zeros((len(values), capacity, *values[0].shape[1:]))
    for i, value in enumerate(values):
        result[i, :len(value)] = value
    return result


def _compact_original_anchor_features(cfg, comparisons, feature_model, spec, original_counts, *,
                                      prompt_indices=None, student=None):
    """Cache per-prompt features and, when requested, the corresponding RGB images."""
    from .models import StudentSampler
    from .prepare import atomic_save, sample_seed

    root = Path(cfg.output) / 'geometry-anchors' / 'original-compact'
    spec_hash = fingerprint(spec)
    count_hash = fingerprint([int(n) for n in original_counts])
    features, scores, gradients = [], [], []
    for i in (range(len(comparisons)) if prompt_indices is None else prompt_indices):
        row, count = comparisons[i], original_counts[i]
        started = time.monotonic()
        generation_seconds = 0.
        newly_generated = 0
        count = int(count)
        seeds = [sample_seed(cfg.seed, 'comparison-original-anchor', i, j) for j in range(count)]
        expected = dict(schema_version=1, protocol_hash=spec_hash, source_counts_sha256=count_hash,
                        prompt_sha256=fingerprint(row['prompt']), prompt_id=i, samples=count, seeds=seeds)
        path = root / f'{i:06d}.pt'
        image_dir = root.parent / 'original-png' / f'{i:06d}'
        if path.exists():
            cached = torch.load(path, map_location='cpu', weights_only=True)
            if cached.get('identity') != expected:
                raise ValueError('Compact original-anchor cache identity changed; use a fresh output')
            if cfg.save_original_anchor_pngs:
                hashes = cached.get('png_sha256', [])
                if len(hashes) != count or any(sha(image_dir / f'{j:04d}.png') != h
                                                for j, h in enumerate(hashes)):
                    raise ValueError(f'Original PNG cache differs for prompt {i}')
        else:
            if student is None:
                student = StudentSampler(cfg, trainable=False)
            conditioning = student.conditioning(row['prompt'])
            per_prompt, image_hashes = [], []
            png_hashes = []
            if cfg.save_original_anchor_pngs:
                from PIL import Image
                image_dir.mkdir(parents=True, exist_ok=True)
            for j, seed in enumerate(seeds):
                generation_started = time.monotonic()
                with torch.no_grad():
                    image = student.sample(student.noise(seed), conditioning).detach().float()
                    if (image.shape != (1, 3, cfg.student_resolution, cfg.student_resolution)
                            or not torch.isfinite(image).all() or image.min() < 0 or image.max() > 1):
                        raise FloatingPointError('Invalid original-student geometry anchor image')
                    image_hashes.append(_tensor_checksum(image))
                    if cfg.save_original_anchor_pngs:
                        png = image_dir / f'{j:04d}.png'
                        temporary = png.with_suffix('.png.tmp')
                        rgb = (image[0].permute(1, 2, 0) * 255).round().byte().cpu().numpy()
                        Image.fromarray(rgb).save(temporary, format='PNG', compress_level=1)
                        temporary.replace(png)
                        png_hashes.append(sha(png))
                    generation_seconds += time.monotonic() - generation_started
                    newly_generated += 1
                    per_prompt.append(feature_model.encode_images(image.to(feature_model.device)).cpu())
            f = torch.cat(per_prompt).to(feature_model.device)
            with torch.no_grad():
                text = feature_model.encode_text([row['prompt']]).expand(len(f), -1)
                score = feature_model.score(f, text)
            gradient = feature_model.gradients(f, text)
            if not all(torch.isfinite(value).all() for value in (f, score, gradient)):
                raise FloatingPointError('Non-finite compact original-anchor features, scores or gradients')
            cached = dict(identity=expected, features=f.detach().cpu(), scores=score.detach().cpu(),
                          gradients=gradient.detach().cpu(), generated_image_sha256=image_hashes)
            cached['generated_image_sha256_digest'] = fingerprint(image_hashes)
            if cfg.save_original_anchor_pngs:
                cached['png_sha256'] = png_hashes
            cached['tensor_sha256'] = {name: _tensor_checksum(cached[name])
                                       for name in ('features', 'scores', 'gradients')}
            atomic_save(cached, path)
        if (not isinstance(cached.get('generated_image_sha256'), list)
                or len(cached['generated_image_sha256']) != count
                or any(not isinstance(h, str) or len(h) != 64 for h in cached['generated_image_sha256'])
                or cached.get('generated_image_sha256_digest') != fingerprint(cached['generated_image_sha256'])):
            raise ValueError('Compact original-anchor image provenance changed')
        for name in ('features', 'scores', 'gradients'):
            value = cached.get(name)
            if (not isinstance(value, torch.Tensor) or value.shape[0] != count
                    or not torch.isfinite(value).all()
                    or cached.get('tensor_sha256', {}).get(name) != _tensor_checksum(value)):
                raise ValueError('Compact original-anchor tensor checksum changed')
        if (cached['features'].ndim != 2 or cached['gradients'].shape != cached['features'].shape
                or cached['scores'].shape != (count,)):
            raise ValueError('Compact original-anchor feature dimensions changed')
        features.append(cached['features'])
        scores.append(cached['scores'])
        gradients.append(cached['gradients'])
        print('ORIGINAL_ANCHORS ' + json.dumps(dict(completed_prompts=i+1, total_prompts=len(comparisons),
            samples=count, newly_generated=newly_generated, generation_seconds=generation_seconds,
            seconds_this_prompt=time.monotonic()-started, compact_cache_bytes=path.stat().st_size)), flush=True)
    return tuple(_padded_bank(bank) for bank in (features, scores, gradients))


def _original_anchor_features(cfg, comparisons, feature_model, spec):
    """Cache immutable original-student images, with no PIL/JPEG round trip."""
    from .models import StudentSampler
    from .prepare import atomic_save, sample_seed

    root = Path(cfg.output) / 'geometry-anchors' / 'original'
    spec_hash = fingerprint(spec)
    student = None
    features, scores, gradients = [], [], []
    for i, row in enumerate(comparisons):
        per_prompt = []
        conditioning = None
        for j in range(cfg.anchors_per_source):
            seed = sample_seed(cfg.seed, 'comparison-original-anchor', i, j)
            expected = dict(protocol_hash=spec_hash, prompt_sha256=fingerprint(row['prompt']),
                            prompt_id=i, sample_index=j, seed=seed)
            path = root / f'{i:06d}' / f'{j:04d}.pt'
            if path.exists():
                cached = torch.load(path, map_location='cpu', weights_only=True)
                if cached.get('identity') != expected:
                    raise ValueError('Original-anchor cache identity changed; use a fresh output')
                image = cached.get('image')
                if not isinstance(image, torch.Tensor) or cached.get('image_sha256') != _tensor_checksum(image):
                    raise ValueError('Original-anchor cached image checksum changed')
            else:
                if student is None:
                    student = StudentSampler(cfg, trainable=False)
                if conditioning is None:
                    conditioning = student.conditioning(row['prompt'])
                with torch.no_grad():
                    image = student.sample(student.noise(seed), conditioning).detach().cpu().float()
                if (image.shape != (1, 3, cfg.student_resolution, cfg.student_resolution)
                        or not torch.isfinite(image).all() or image.min() < 0 or image.max() > 1):
                    raise FloatingPointError('Invalid original-student geometry anchor image')
                atomic_save(dict(identity=expected, image=image, image_sha256=_tensor_checksum(image)), path)
            if (image.dtype != torch.float32 or image.shape != (1, 3, cfg.student_resolution, cfg.student_resolution)
                    or not torch.isfinite(image).all() or image.min() < 0 or image.max() > 1):
                raise ValueError('Invalid original-anchor cached tensor')
            with torch.no_grad():
                per_prompt.append(feature_model.encode_images(image.to(feature_model.device)).cpu())
        f = torch.cat(per_prompt).to(feature_model.device)
        with torch.no_grad():
            text = feature_model.encode_text([row['prompt']]).expand(len(f), -1)
            score = feature_model.score(f, text)
        gradient = feature_model.gradients(f, text)
        if not all(torch.isfinite(x).all() for x in (f, score, gradient)):
            raise FloatingPointError('Non-finite original-anchor features, scores or gradients')
        features.append(f.cpu())
        scores.append(score.cpu())
        gradients.append(gradient.cpu())
        if (i + 1) % 16 == 0:
            print(f'ORIGINAL_ANCHORS {i + 1}/{len(comparisons)}', flush=True)
    return tuple(map(torch.stack, (features, scores, gradients)))


def build_geometry(cfg):
    from .numerics import run_with_numerics
    return run_with_numerics(cfg, 'geometry', _build_geometry, cfg)


def _build_geometry(cfg):
    from PIL import Image, ImageOps
    from .image_preprocessing import image_tensor
    from .models import PickScoreFeatures
    from .prepare import atomic_save, initialize_output

    root = Path(cfg.output)
    manifest = root / 'data/comparisons.jsonl'
    comparisons = rows(manifest)
    if sha(manifest) != cfg.comparison_manifest_sha256:
        raise ValueError('Comparison manifest changed')
    mode = getattr(cfg, 'geometry_anchors', 'teacher_only')
    variable = getattr(cfg, 'variable_teacher_samples', False)
    if variable:
        teacher_counts = torch.tensor(teacher_sample_counts(manifest, cfg.min_teacher_samples, cfg.teacher_samples))
        count = cfg.teacher_samples
        if mode != 'balanced_fill':
            raise ValueError('Variable teacher banks require balanced_fill geometry')
    else:
        count = teacher_sample_count(manifest)
        if count != cfg.teacher_samples:
            raise ValueError('Configured teacher_samples differs from the cached teacher bank')
        teacher_counts = torch.full((len(comparisons),), count, dtype=torch.long)
    if mode not in ('teacher_only', 'balanced', 'balanced_fill'):
        raise ValueError('Unknown geometry_anchors mode')
    if mode == 'balanced' and not 1 <= cfg.anchors_per_source <= count:
        raise ValueError('Balanced geometry requires enough distinct teacher images; import more images first')
    if mode == 'balanced_fill':
        total = getattr(cfg, 'geometry_anchor_total', 64)
        if type(total) is not int or total <= int(teacher_counts.max()):
            raise ValueError('Balanced-fill geometry needs positive original-student anchor counts')
        original_counts = total - teacher_counts
        source_counts = torch.stack((teacher_counts, original_counts), dim=1)
        source_counts_hash = fingerprint(source_counts.tolist())
    mask = np.array([r['split'] == 'train' for r in comparisons])
    prompts = [r['prompt'] for r in comparisons if r['split'] == 'train']
    initialize_output(cfg, prompts)
    spec = protocol(cfg, prompts)
    model = PickScoreFeatures(cfg)
    all_features, all_gradients, all_scores = [], [], []
    for i, row in enumerate(comparisons):
        f = []
        for name, expected_hash in zip(row['images'], row['image_sha256']):
            image_path = root / 'data' / name
            if sha(image_path) != expected_hash:
                raise ValueError('Cached teacher image changed before geometry construction')
            if cfg.teacher_image_policy == 'student_resolution':
                pixels = image_tensor(image_path, cfg.student_resolution).to(model.device)
            else:
                # Keep the historical native preprocessing path byte-for-byte.
                with Image.open(image_path) as im:
                    rgb = np.asarray(ImageOps.exif_transpose(im).convert('RGB')).copy()
                pixels = torch.from_numpy(rgb).permute(2, 0, 1)[None].to(model.device).float() / 255
            with torch.no_grad():
                f.append(model.encode_images(pixels))
        with torch.no_grad():
            features = torch.cat(f)
            text = model.encode_text([row['prompt']]).expand(len(features), -1)
            scores = model.score(features, text)
        g = model.gradients(features, text)
        if not torch.isfinite(features).all() or not torch.isfinite(scores).all() or not torch.isfinite(g).all():
            raise FloatingPointError('Non-finite cached comparison features, scores or gradients')
        all_features.append(features.cpu())
        all_scores.append(scores.cpu())
        all_gradients.append(g.cpu())
        if (i + 1) % 16 == 0:
            print(f'COMPARISON_GRADIENTS {i + 1}/{len(comparisons)}', flush=True)
    if variable:
        f, scores, teacher_gradients = (_padded_bank(values, count)
                                        for values in (all_features, all_scores, all_gradients))
    else:
        f, scores, teacher_gradients = map(torch.stack, (all_features, all_scores, all_gradients))
    original_features = original_scores = original_gradients = None
    weights = None
    if mode == 'balanced':
        original_features, original_scores, original_gradients = _original_anchor_features(cfg, comparisons, model, spec)
    if mode == 'balanced_fill':
        original_features, original_scores, original_gradients = _compact_original_anchor_features(
            cfg, comparisons, model, spec, original_counts)
        gradients, weights = assemble_balanced_fill_gradients(teacher_gradients, original_gradients,
                                                              teacher_counts, total)
    else:
        gradients = assemble_anchor_gradients(teacher_gradients, original_gradients, cfg.anchors_per_source)
    h, ev, vectors, u, hc, roots = geometry_matrices(gradients.numpy(), mask, cfg.rank, weights=weights)
    bank = dict(protocol=spec, protocol_hash=fingerprint(spec), H=torch.from_numpy(h),
                U=torch.from_numpy(u).float(), Hc=torch.from_numpy(hc[mask]).float(),
                root=torch.from_numpy(roots[mask]).float(), eigenvalues=torch.from_numpy(ev.copy()),
                gradients=gradients[mask], teacher_features=f[mask], teacher_scores=scores[mask])
    comparison_bank = dict(gradients=teacher_gradients, features=f, scores=scores,
                          train_mask=torch.from_numpy(mask), roots=torch.from_numpy(roots).float())
    if mode in ('balanced', 'balanced_fill'):
        bank.update(original_anchor_features=original_features[mask], original_scores=original_scores[mask])
        comparison_bank.update(anchor_gradients=gradients, original_anchor_features=original_features,
                               original_scores=original_scores, geometry_anchors=mode,
                               protocol_hash=fingerprint(spec))
    if mode == 'balanced_fill':
        teacher_mask = torch.arange(count)[None, :] < teacher_counts[:, None]
        original_mask = torch.arange(original_features.shape[1])[None, :] < original_counts[:, None]
        bank.update(teacher_counts=teacher_counts[mask], teacher_mask=teacher_mask[mask],
                    original_counts=original_counts[mask], original_mask=original_mask[mask],
                    anchor_weights=weights[mask], anchor_source_counts=source_counts[mask],
                    anchor_source_counts_sha256=fingerprint(source_counts[mask].tolist()), geometry_anchors=mode)
        comparison_bank.update(teacher_counts=teacher_counts, teacher_mask=teacher_mask,
                               original_counts=original_counts, original_mask=original_mask,
                               anchor_weights=weights, anchor_source_counts=source_counts,
                               anchor_source_counts_sha256=source_counts_hash)
    atomic_save(bank, root / 'geometry.pt')
    atomic_save(comparison_bank, root / 'comparison-features.pt')
    available = int((ev > ev[0] * 1e-10).sum())
    held_g = gradients.numpy()[~mask].astype(np.float64)
    if weights is not None:
        # Energy diagnostics must use the same source weighting as H and Hc.
        held_g *= np.sqrt(weights.numpy()[~mask])[..., None]
    heldout = capture(held_g, vectors) if available >= 128 and len(held_g) >= 2 and np.square(held_g).sum() > 0 else None
    retention = float(np.square(held_g @ u).sum() / np.square(held_g).sum()) if np.square(held_g).sum() > 0 else None
    agreement = preference_agreement(comparisons, scores, mask)
    selection = json.loads((root / 'data/selection.json').read_text())
    report = dict(rank=cfg.rank, feature_dimension=h.shape[0], train_comparisons=int(mask.sum()),
        heldout_comparisons=int((~mask).sum()), train_gradients=int(mask.sum() * gradients.shape[1]),
        numerical_rank=available, geometry_anchors=mode, teacher_samples=count,
        anchors_per_prompt=gradients.shape[1], anchors_per_source=cfg.anchors_per_source if mode == 'balanced' else None,
        eigenvalues=ev.tolist(), trace_H=float(np.trace(h)), retained_energy=float(ev[:cfg.rank].sum() / ev.sum()),
        heldout_retained_energy=retention, rank_comparison=heldout,
        conditional_geometry=conditional_geometry_diagnostics(gradients.numpy(), u, hc, mask, weights=weights),
        source_reward_separation=source_reward_separation(scores, original_scores, mask,
            teacher_counts if variable else None, original_counts if mode == 'balanced_fill' else None),
        **agreement,
        data_source=selection['request']['dataset'], source_counts=selection.get('source_counts', {}),
        selection_provenance='data/selection.json', source_provenance='data/comparisons.jsonl',
        comparison_manifest_sha256=cfg.comparison_manifest_sha256,
        coordinates='PickScore post-layernorm CLS before projection/normalization',
        gradient='Scalar PickScore gradient at each anchor; preference labels do not weight H or the OT targets',
        teacher='All cached SDXL-family teacher images, equally weighted as targets',
        teacher_image_policy=cfg.teacher_image_policy,
        teacher_input_resolution=cfg.student_resolution if cfg.teacher_image_policy == 'student_resolution' else None,
        teacher_image_preprocessing=spec.get('teacher_image_preprocessing', 'Native EXIF-oriented RGB'),
        preprocessing=spec['preprocess'],
        limitations=('Equal teacher/original-student geometry; fixed before training. Held-out anchors do not fit U. '
                     if mode in ('balanced', 'balanced_fill') else 'Source-specific teacher-only geometry. ') +
                    'Energy is not preference accuracy; unlabeled banks cannot measure human-label agreement.')
    if mode == 'balanced_fill':
        report.update(teacher_samples_capacity=count, variable_teacher_samples=variable,
            teacher_count_histogram=dict(Counter(str(int(n)) for n in teacher_counts)),
            original_anchor_count_histogram=dict(Counter(str(int(n)) for n in original_counts)),
            anchor_source_counts_sha256=source_counts_hash,
            original_anchor_cache_bytes=sum(path.stat().st_size for path in
                (root/'geometry-anchors/original-compact').glob('*.pt')),
            anchor_weighting='Equal prompt weight; 0.5/teacher_count per SDXL anchor and '
                             '0.5/original_count per frozen SD1.5 anchor',
            original_anchor_cache='Compact per-prompt features, scores, gradients, seeds and image tensor hashes')
        if cfg.save_original_anchor_pngs:
            report['original_anchor_images'] = dict(directory='geometry-anchors/original-png',
                format='8-bit RGB PNG', images=sum(map(int, original_counts)),
                layout='{prompt_id:06d}/{sample_index:04d}.png', checksums='original-compact per-prompt png_sha256')
    write_json(root / 'geometry-report.json', report)
    write_json(root / 'geometry-integrity.json', dict(schema_version=1,
        protocol_hash=fingerprint(spec), sha256={name: sha(root / name) for name in
            ('geometry.pt', 'comparison-features.pt', 'data/comparisons.jsonl')}))
    print('GEOMETRY_READY', json.dumps({k: v for k, v in report.items()
                                      if k not in ('eigenvalues', 'conditional_geometry')}), flush=True)
