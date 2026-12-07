"""Select a 512px training bank from the larger cached Pick-a-Pic pool.

This command checks cached dimensions with Pillow. It verifies and reuses source image
bytes, prompts, splits and pinned models; it never loads a model or copies a
feature bank, geometry, generated anchor cache, checkpoint or optimizer state.
The source remains untouched. Geometry must subsequently be rebuilt on a GPU.
"""
from __future__ import annotations

import argparse
from collections import Counter
from copy import deepcopy
import errno
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import time

from .config import Config, fingerprint, protocol, read_prompts
from .public_banks import atomic_json, file_sha, read_jsonl, write_jsonl
from .subset_public_banks import _validate_rows


SOURCE_FILES = ('resolved-config.json', 'request.json', 'data/comparisons.jsonl',
                'data/selection.json', 'train-prompts.jsonl', 'prepared-models.json')
SOURCE_PROFILE = dict(student_resolution=256, teacher_source='cached_comparisons',
    teacher_image_policy='student_resolution', variable_teacher_samples=True,
    geometry_anchors='balanced_fill', geometry_anchor_total=64,
    teacher_samples=32, teacher_batch=32, student_batch=32, ot_sample_policy='match_teacher',
    precision='fp32', strict_numerics=True, student_steps=10, gradient_steps=10,
    student_guidance=7.5, rank=64, lora_rank=8, seed=329,
    checkpoint_every=200, learning_rate=1e-5, max_grad_norm=1.,
    preservation_weight=0., prompt_sampling='shuffled_epochs', activation_checkpointing=True)
SPLIT_COUNTS = {'train': 1000, 'heldout': 200}
TARGET_PRESET = Path(__file__).parent / 'configs/public1k64-inputs-512-ddim20-last4-dev200.json'


def read_json(path):
    return json.loads(Path(path).read_text())


def checked_file(root, name):
    relative = Path(name)
    path = root / relative
    if (relative.is_absolute() or '..' in relative.parts or not path.is_file()
            or not path.resolve().is_relative_to(root)):
        raise ValueError(f'Missing or external source file: {name}')
    return path


def reuse_image(source_data, target_data, name, checksum):
    """Link verified immutable-by-contract bytes; copy on unsupported filesystems."""
    relative = Path(name)
    if not relative.parts or relative.parts[0] != 'images':
        raise ValueError('Teacher images must remain inside data/images')
    source = checked_file(source_data, name).resolve()
    if not re.fullmatch(r'[0-9a-f]{64}', checksum) or file_sha(source) != checksum:
        raise ValueError('Source teacher image checksum changed')
    target = target_data / relative
    target.parent.mkdir(parents=True, exist_ok=True)
    storage = 'hardlink'
    try:
        os.link(source, target)
    except OSError as error:
        if error.errno not in (errno.EXDEV, errno.EPERM, errno.EACCES,
                               errno.ENOTSUP, errno.EOPNOTSUPP):
            raise
        with source.open('rb') as reader, target.open('xb') as writer:
            shutil.copyfileobj(reader, writer, 1024 * 1024)
        storage = 'copy'
    if file_sha(target) != checksum:
        raise ValueError('Teacher image changed during reuse')
    return storage, target.stat().st_size


def geometry_arguments(output, request):
    output = Path(output).resolve()
    arguments = ['--config', str(output / 'resolved-config.json'), '--output', str(output)]
    for key in ('train_pairs', 'eval_pairs', 'eval_samples', 'updates', 'precision', 'max_rows'):
        arguments.extend(['--' + key.replace('_', '-'), str(request[key])])
    arguments.extend(['--manifest', request['manifest'], '--images', request['images'],
                      '--allow-unlabeled', '--resume', '--stop-after', 'geometry'])
    return arguments


def select_images(rows, data, resolution):
    """Prefer the fullest usable banks in each original split, breaking ties in source order."""
    from PIL import Image, UnidentifiedImageError

    eligible = {split: [] for split in SPLIT_COUNTS}
    skipped = Counter()
    fields = ('images', 'image_sha256', 'decoded_hashes', 'uids', 'generators')
    for row in rows:
        keep = []
        for index, name in enumerate(row['images']):
            path = data / name
            if Path(name).parts[:1] != ('images',) or not path.resolve().is_relative_to(data):
                raise ValueError('Invalid teacher image path in source manifest')
            try:
                with Image.open(path) as image:
                    usable = min(image.size) >= resolution
            except (FileNotFoundError, UnidentifiedImageError):
                skipped['missing_or_unreadable'] += 1
                continue
            if usable:
                keep.append(index)
            else:
                skipped['below_resolution'] += 1
        if len(keep) < 2:
            continue
        filtered = dict(row, **{field: [row[field][i] for i in keep] for field in fields})
        provenance = row.get('provenance', {})
        if 'source_locators' in provenance:
            filtered['provenance'] = dict(provenance, source_locators=[provenance['source_locators'][i] for i in keep])
        eligible[row['split']].append(filtered)
    selected = []
    for split, quota in SPLIT_COUNTS.items():
        candidates = eligible[split]
        if len(candidates) < quota:
            raise ValueError(f'{split} has {len(candidates)} eligible prompts for {quota} slots at {resolution}px')
        candidates.sort(key=lambda row: -len(row['images']))
        selected.extend(sorted(candidates[:quota], key=lambda row: row['prompt_id']))
    return [dict(row, prompt_id=i) for i, row in enumerate(selected)], skipped


def select_capped_images(rows, data, resolution, count):
    """Use the largest source banks in their existing tie order; hash-sample without reward labels."""
    from PIL import Image

    selected = []
    fields = ('images', 'image_sha256', 'decoded_hashes', 'uids', 'generators')
    for split, quota in SPLIT_COUNTS.items():
        candidates = sorted((r for r in rows if r['split'] == split and len(r['images']) >= count),
                            key=lambda r: (-len(r['images']), r['prompt_id']))
        if len(candidates) < quota:
            raise ValueError(f'{split} has fewer than {quota} banks with {count} images')
        for row in sorted(candidates[:quota], key=lambda r: r['prompt_id']):
            indices = sorted(range(len(row['images'])), key=lambda j: hashlib.sha256(
                f"329:{row['prompt_key']}:{row['uids'][j]}".encode()).digest())[:count]
            keep = sorted(indices)
            subset = dict(row, prompt_id=len(selected), **{k: [row[k][j] for j in keep] for k in fields})
            provenance = row.get('provenance', {})
            if 'source_locators' in provenance:
                subset['provenance'] = dict(provenance, source_locators=[provenance['source_locators'][j] for j in keep])
            for name in subset['images']:
                with Image.open(checked_file(data, name)) as im:
                    if min(im.size) < resolution:
                        raise ValueError(f'Selected image below {resolution}px: {name}')
            selected.append(subset)
    return selected


def prepare_resolution(source, output, *, resolution=512, short_schedule=False):
    if type(resolution) is not int or resolution != 512:
        raise ValueError('This explicit experiment prepares resolution 512 only')
    source, output = Path(source).resolve(), Path(output).resolve()
    if output.exists():
        raise FileExistsError('Resolution output already exists; choose a fresh directory')
    if output.is_relative_to(source) or source.is_relative_to(output):
        raise ValueError('Source and output must be separate experiment directories')
    started = time.monotonic()
    hashes = {name: file_sha(checked_file(source, name)) for name in SOURCE_FILES}
    cfg = Config.load(source / 'resolved-config.json')
    if any(getattr(cfg, name) != value for name, value in SOURCE_PROFILE.items()):
        raise ValueError('Source does not match the prepared public 256px comparison-bank settings')
    if (Path(cfg.output).resolve() != source
            or Path(cfg.prompts).resolve() != source / 'train-prompts.jsonl'):
        raise ValueError('Source config paths do not identify this input bank')
    request, selection = read_json(source / 'request.json'), read_json(source / 'data/selection.json')
    if (request['train_pairs'] < SPLIT_COUNTS['train'] or request['eval_pairs'] < SPLIT_COUNTS['heldout']
            or (request.get('precision'), request.get('allow_unlabeled')) != (cfg.precision, True)
            or type(request.get('max_rows')) is not int or request['max_rows'] < 1):
        raise ValueError('Source must cover the requested training and development prompt counts')
    for name, value in SOURCE_PROFILE.items():
        if request.get('config', {}).get(name, getattr(Config(), name)) != value:
            raise ValueError(f'Source requested configuration differs: {name}')
    resolved_fields = {'output', 'prompts', 'teacher_model', 'teacher_revision',
                       'teacher_variant', 'comparison_manifest_sha256'}
    requested_cfg = Config(**request['config'])
    if any(value != getattr(cfg, name) for name, value in requested_cfg.to_dict().items()
           if name not in resolved_fields):
        raise ValueError('Source requested and resolved scientific configurations differ')
    manifest_sha = hashes['data/comparisons.jsonl']
    if (cfg.comparison_manifest_sha256 != manifest_sha or cfg.teacher_revision != manifest_sha
            or selection.get('manifest_sha256') != manifest_sha):
        raise ValueError('Source comparison manifest checksum differs from its metadata')
    rows = list(read_jsonl(source / 'data/comparisons.jsonl'))
    source_counts = _validate_rows(rows, cfg, selection, request)
    prompts = read_prompts(source / 'train-prompts.jsonl')
    if prompts != [row['prompt'] for row in rows if row['split'] == 'train']:
        raise ValueError('Training prompts differ from the exact selected source rows')
    models = read_json(source / 'prepared-models.json')
    pins = [(cfg.student_model, cfg.student_revision), (cfg.pickscore_model, cfg.pickscore_revision),
            (cfg.pickscore_processor, cfg.processor_revision)]
    if (any(not re.fullmatch(r'[0-9a-f]{40}', revision) for _, revision in pins)
            or [(row['model'], row['revision']) for row in models] != pins
            or any(not row.get('snapshot') for row in models)):
        raise ValueError('Prepared model snapshots differ from the pinned source models')
    old_protocol = protocol(cfg, prompts)
    if (source / 'protocol.json').exists():
        hashes['protocol.json'] = file_sha(checked_file(source, 'protocol.json'))
        if read_json(source / 'protocol.json') != old_protocol:
            raise ValueError('Source protocol differs from resolved settings')
    target_cfg = Config.load(TARGET_PRESET)
    for key in ('student_model', 'student_revision', 'student_variant', 'pickscore_model', 'pickscore_revision',
                'pickscore_processor', 'processor_revision'):
        if getattr(cfg, key) != getattr(target_cfg, key):
            raise ValueError(f'Source model pin differs from the 512px preset: {key}')
    if short_schedule:
        rows = select_capped_images(rows, source / 'data', resolution, 16)
        skipped = Counter()
        target_cfg.teacher_samples = target_cfg.teacher_batch = target_cfg.student_batch = 16
        target_cfg.geometry_anchor_total = 32
        target_cfg.student_steps = 10
        target_cfg.gradient_steps = target_cfg.lora_active_steps = 2
    else:
        rows, skipped = select_images(rows, source / 'data', resolution)
    prompts = [row['prompt'] for row in rows if row['split'] == 'train']
    output.mkdir(parents=True)
    storage, image_bytes = Counter(), 0
    try:
        for index, row in enumerate(rows):
            for name, checksum in zip(row['images'], row['image_sha256']):
                method, size = reuse_image(source / 'data', output / 'data', name, checksum)
                storage[method] += 1
                image_bytes += size
            if (index + 1) % 32 == 0 or index + 1 == len(rows):
                print(f'RESOLUTION_IMAGES {index+1}/{len(rows)} prompts verified', flush=True)
        manifest = output / 'data/comparisons.jsonl'
        write_jsonl(manifest, rows)
        write_jsonl(output / 'train-prompts.jsonl', ({'prompt': p} for p in prompts))
        shutil.copyfile(source / 'prepared-models.json', output / 'prepared-models.json')
        if file_sha(output / 'prepared-models.json') != hashes['prepared-models.json']:
            raise ValueError('Prepared model pins changed during copying')
        target_sha = file_sha(manifest)
        target_cfg.output, target_cfg.prompts = str(output), str(output / 'train-prompts.jsonl')
        target_cfg.teacher_model = cfg.teacher_model
        target_cfg.comparison_manifest_sha256 = target_cfg.teacher_revision = target_sha
        resolved = target_cfg.to_dict()
        new_protocol = protocol(target_cfg, prompts)
        changes = {key for key in old_protocol if old_protocol[key] != new_protocol.get(key)}
        new_request = deepcopy(request)
        new_request.update(config=resolved, manifest=str(manifest), images=str(output / 'data'),
            train_pairs=SPLIT_COUNTS['train'], eval_pairs=SPLIT_COUNTS['heldout'], eval_samples=4, updates=target_cfg.updates)
        new_selection = dict(counts=SPLIT_COUNTS, manifest_sha256=target_sha, parent_manifest_sha256=manifest_sha,
            split_policy='Keep original splits. Prefer larger 512-capable banks, then existing prompt-hash order.',
            generator_counts=dict(Counter(g for row in rows for g in row['generators'])),
            source_counts=dict(Counter(row.get('source', 'local manifest') for row in rows)),
            labeled_counts={split: 0 for split in SPLIT_COUNTS}, scanned_rows=sum(source_counts.values()))
        new_selection['request'] = dict(train_pairs=new_request['train_pairs'], eval_pairs=new_request['eval_pairs'],
            seed=cfg.seed, manifest_sha256=target_sha, dataset='local manifest', dataset_revision=None,
            generator_prefix='stable-diffusion-xl', max_rows=request['max_rows'], allow_unlabeled=True,
            teacher_samples=target_cfg.teacher_samples, variable_teacher_samples=True,
            min_teacher_samples=target_cfg.min_teacher_samples)
        new_selection['source_manifest'] = new_request['manifest']
        if short_schedule:
            new_selection['split_policy'] = ('Largest original cached banks per split, ties in source order. '
                'Sixteen images per prompt selected by seeded prompt-key/UID hash without using scores.')
        atomic_json(output / 'data/selection.json', new_selection)
        atomic_json(output / 'resolved-config.json', resolved)
        atomic_json(output / 'request.json', new_request)
        atomic_json(output / 'protocol.json', new_protocol)
        for name in SOURCE_FILES:
            destination = output / 'parent-provenance' / name
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source / name, destination)
        if any(file_sha(source / name) != value for name, value in hashes.items()):
            raise ValueError('Source metadata changed during preparation')
        for row in rows:
            for name, checksum in zip(row['images'], row['image_sha256']):
                if file_sha(checked_file(source / 'data', name)) != checksum:
                    raise ValueError('Source teacher image changed during preparation')
        destination_files = (*SOURCE_FILES, 'protocol.json')
        report = dict(schema_version=1, status='complete', source=str(source), output=str(output),
            source_resolution=cfg.student_resolution, student_resolution=resolution,
            counts_by_split=SPLIT_COUNTS, parent_counts_by_split=source_counts,
            teacher_count_histogram={split: dict(Counter(len(r['images']) for r in rows if r['split']==split))
                                     for split in SPLIT_COUNTS},
            skipped_source_images=dict(skipped), prompt_count=len(rows), image_count=sum(storage.values()),
            image_storage=dict(storage), image_bytes=image_bytes,
            source_sha256=hashes, prepared_sha256={name: file_sha(output / name) for name in destination_files},
            source_protocol_sha256=fingerprint(old_protocol), target_protocol_sha256=fingerprint(new_protocol),
            changed_protocol_fields=sorted(changes),
            geometry_arguments=geometry_arguments(output, new_request),
            geometry_ready=False, anchor_cache_transferred=False,
            initialization='Fresh geometry, adapters and optimizers; no 256-pixel state is reused.',
            required_recomputation=['512 teacher features/scores/gradients and DPO PickScore labels',
                '512 original SD1.5 anchor generations/features/scores/gradients',
                'H, U, H_c and local roots with unchanged 50/50 source weighting'],
            image_validation='Source decoded-pixel/UID uniqueness, native dimensions and selected encoded byte checksums verified.',
            limitations=['Preferring full image banks selects frequently occurring prompts.',
                'Hard-linked image files must remain immutable; neither source nor destination may rewrite them.',
                'Development prompts were reused during earlier diagnostics; this is not an untouched test set.'],
            seconds_this_invocation=time.monotonic()-started)
        atomic_json(output / 'resolution-preparation.json', report)
        atomic_json(output / 'status.json', dict(status='prepared', stage='resolution-ready-for-geometry',
            precision=cfg.precision, student_resolution=resolution,
            seconds_this_invocation=time.monotonic()-started))
        print('RESOLUTION_PREPARED ' + json.dumps(dict(output=str(output), resolution=resolution,
            **SPLIT_COUNTS, image_storage=dict(storage))), flush=True)
        return report
    except BaseException as error:
        atomic_json(output / 'status.json', dict(status='failed', stage='resolution-preparation',
            error=f'{type(error).__name__}: {error}'))
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--resolution', type=int, default=512, choices=(512,))
    parser.add_argument('--short-schedule', action='store_true',
                        help='Use 16 images from each model, ten denoising steps and LoRA on the last two')
    args = parser.parse_args()
    prepare_resolution(**vars(args))


if __name__ == '__main__':
    main()
