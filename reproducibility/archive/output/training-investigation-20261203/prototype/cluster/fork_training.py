#!/usr/bin/env python3
"""Create a fresh optimizer run from a completed, immutable comparison geometry.

Creation uses only the Python standard library. It copies the frozen inputs;
model snapshots remain in the existing shared Hugging Face cache. The run
command validates the copies, then resumes the normal experiment orchestrator.
"""
from __future__ import annotations

import argparse
from collections import Counter
import datetime
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from distillation.config import Config, fingerprint, protocol, read_prompts, write_json


FROZEN_FILES = (
    'resolved-config.json', 'request.json', 'train-prompts.jsonl',
    'prepared-models.json', 'protocol.json', 'geometry.pt',
    'comparison-features.pt', 'geometry-report.json', 'geometry.complete',
    'data/comparisons.jsonl', 'data/selection.json',
)
REQUEST_KEYS = {
    'config', 'train_pairs', 'eval_pairs', 'eval_samples', 'updates', 'precision',
    'manifest', 'images', 'max_rows', 'allow_unlabeled',
}


def digest(path):
    value = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            value.update(chunk)
    return value.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text())


def positive_integer(value, name, minimum=1):
    if type(value) is not int or value < minimum:
        raise ValueError(f'{name} must be an integer >= {minimum}')


def checked_file(root, relative):
    """Accept only regular input files within the frozen run directory."""
    path = root / relative
    if Path(relative).is_absolute() or '..' in Path(relative).parts:
        raise ValueError(f'Unsafe cached input path: {relative}')
    if not path.is_file() or not path.resolve().is_relative_to(root):
        raise ValueError(f'Missing or external cached input: {path}')
    return path


def inspect_bundle(root):
    """Validate the experiment's existing cache contracts without importing Torch."""
    root = Path(root).resolve()
    hashes = {name: digest(checked_file(root, name)) for name in FROZEN_FILES}
    cfg = Config.load(root / 'resolved-config.json')
    from distillation.integrity import verify_geometry_receipt
    verify_geometry_receipt(root, cfg)
    receipt = root / 'geometry-integrity.json'
    if receipt.exists():
        hashes[receipt.name] = digest(receipt)
    if cfg.strict_numerics:
        name = 'numerics-geometry.json'
        hashes[name] = digest(checked_file(root, name))
    if Path(cfg.output).resolve() != root or Path(cfg.prompts).resolve() != root / 'train-prompts.jsonl':
        raise ValueError('Resolved config must point to this run and its train-prompts.jsonl')
    if cfg.teacher_source != 'cached_comparisons':
        raise ValueError('Only cached-comparison geometry can be reused')
    request = read_json(root / 'request.json')
    request.setdefault('allow_unlabeled', False)
    if set(request) != REQUEST_KEYS:
        raise ValueError('Unsupported request.json fields')
    for key, minimum in [('train_pairs', 64), ('eval_pairs', 8), ('eval_samples', 2), ('max_rows', 1)]:
        positive_integer(request[key], key, minimum)
    if request['config'].get('seed', 329) != cfg.seed:
        raise ValueError('Requested and resolved random seeds differ')
    if request['updates'] is not None and request['updates'] != cfg.updates:
        raise ValueError('Requested and resolved update counts differ')
    if request['precision'] not in ('auto', cfg.precision):
        raise ValueError('Requested and resolved precision differ')
    if type(request['allow_unlabeled']) is not bool:
        raise ValueError('allow_unlabeled must be a boolean')

    manifest_hash = hashes['data/comparisons.jsonl']
    selection = read_json(root / 'data/selection.json')
    selected_request = selection['request'].copy()
    selected_request.setdefault('allow_unlabeled', False)
    if (selection['manifest_sha256'] != manifest_hash
            or cfg.comparison_manifest_sha256 != manifest_hash
            or cfg.teacher_revision != manifest_hash):
        raise ValueError('Canonical comparison manifest hash does not match its pinned metadata')
    expected = dict(selected_request, train_pairs=request['train_pairs'],
                    eval_pairs=request['eval_pairs'], seed=cfg.seed,
                    max_rows=request['max_rows'], allow_unlabeled=request['allow_unlabeled'],
                    generator_prefix='stable-diffusion-xl')
    source_manifest = None
    if request['manifest']:
        source_manifest = Path(request['manifest'])
        if not source_manifest.is_absolute() or not source_manifest.is_file() or not request['images']:
            raise ValueError('Original input manifest or its --images setting is missing')
        expected.update(manifest_sha256=digest(source_manifest), dataset='local manifest', dataset_revision=None)
    elif request['allow_unlabeled']:
        raise ValueError('Unlabeled pairs require the original input manifest')
    else:
        if selected_request.get('dataset') == 'local manifest' or not selected_request.get('dataset_revision'):
            raise ValueError('Downloaded data must retain its pinned dataset revision')
        expected['manifest_sha256'] = None
    if selected_request != expected:
        raise ValueError('Cached data selection does not match the experiment request')

    comparisons = [json.loads(line) for line in (root / 'data/comparisons.jsonl').read_text().splitlines() if line.strip()]
    counts = Counter(row['split'] for row in comparisons)
    wanted = {'train': request['train_pairs'], 'heldout': request['eval_pairs']}
    if dict(counts) != wanted or selection['counts'] != wanted:
        raise ValueError('Cached train/held-out counts differ from the request')
    if len({row['prompt'] for row in comparisons}) != len(comparisons):
        raise ValueError('Cached comparison prompts are not unique across splits')
    for index, row in enumerate(comparisons):
        samples = len(row['images'])
        valid_count = (cfg.min_teacher_samples <= samples <= cfg.teacher_samples
                       if cfg.variable_teacher_samples else samples == cfg.teacher_samples)
        if row['prompt_id'] != index or not valid_count or len(row['image_sha256']) != samples:
            raise ValueError('Comparison ordering or paired image metadata changed')
        for name, checksum in zip(row['images'], row['image_sha256']):
            if not isinstance(name, str) or Path(name).parts[:1] != ('images',):
                raise ValueError('Cached image path must be inside data/images')
            relative = 'data/' + name
            actual = hashes.setdefault(relative, digest(checked_file(root, relative)))
            if actual != checksum:
                raise ValueError(f'Cached image hash changed: {name}')
    prompts = read_prompts(root / 'train-prompts.jsonl')
    if prompts != [row['prompt'] for row in comparisons if row['split'] == 'train']:
        raise ValueError('Training prompt order differs from the geometry data')
    spec = protocol(cfg, prompts)
    if read_json(root / 'protocol.json') != spec:
        raise ValueError('Geometry protocol differs from the resolved config or prompts')
    report = read_json(root / 'geometry-report.json')
    expected_report = dict(rank=cfg.rank, train_comparisons=wanted['train'],
                           heldout_comparisons=wanted['heldout'],
                           comparison_manifest_sha256=manifest_hash, preprocessing=spec['preprocess'])
    if any(report.get(k) != v for k, v in expected_report.items()):
        raise ValueError('Geometry report differs from the frozen protocol or data')
    models = read_json(root / 'prepared-models.json')
    pins = [(cfg.student_model, cfg.student_revision), (cfg.pickscore_model, cfg.pickscore_revision),
            (cfg.pickscore_processor, cfg.processor_revision)]
    if any(not re.fullmatch(r'[0-9a-f]{40}', revision) for _, revision in pins):
        raise ValueError('Model revisions must be pinned commit hashes')
    if [(row['model'], row['revision']) for row in models] != pins or any(not row.get('snapshot') for row in models):
        raise ValueError('Prepared model snapshots do not match the resolved model pins')
    return dict(config=cfg, request=request, protocol=spec, hashes=hashes,
                manifest=source_manifest, comparisons=comparisons)


def create_variant(source, output, learning_rate=1e-5, updates=100, *, preservation_weight=None,
                   student_batch=None, teacher_batch=None, accumulation_steps=None,
                   gradient_steps=None, ot_sample_policy=None, link_inputs=False):
    if isinstance(learning_rate, bool) or not math.isfinite(learning_rate) or learning_rate <= 0:
        raise ValueError('learning_rate must be finite and positive')
    positive_integer(updates, 'updates')
    if preservation_weight is not None and (
            isinstance(preservation_weight, bool) or not math.isfinite(preservation_weight)
            or preservation_weight < 0):
        raise ValueError('preservation_weight must be finite and nonnegative')
    source, output = Path(source).resolve(), Path(output).resolve()
    if output.exists():
        raise FileExistsError(f'Output already exists; run it again to resume, or choose a fresh output: {output}')
    if output.is_relative_to(source) or source.is_relative_to(output):
        raise ValueError('Source and new output must not overlap')
    bundle = inspect_bundle(source)
    cfg = bundle['config']
    settings = dict(learning_rate=learning_rate, updates=updates)
    if ot_sample_policy is not None:
        if ot_sample_policy not in {'fixed', 'match_teacher', 'all_teachers'}:
            raise ValueError('Unknown OT sample policy')
        if ot_sample_policy in {'match_teacher', 'all_teachers'} and not cfg.variable_teacher_samples:
            raise ValueError('This OT sample policy requires a variable teacher bank')
        settings['ot_sample_policy'] = ot_sample_policy
    for key, value in (('student_batch', student_batch), ('teacher_batch', teacher_batch),
                       ('accumulation_steps', accumulation_steps)):
        if value is not None:
            positive_integer(value, key, 1 if key == 'accumulation_steps' else 2)
            settings[key] = value
    if teacher_batch is not None and teacher_batch > cfg.teacher_samples:
        raise ValueError('teacher_batch exceeds the frozen teacher target bank')
    if gradient_steps is not None:
        positive_integer(gradient_steps, 'gradient_steps')
        if gradient_steps > cfg.student_steps:
            raise ValueError('gradient_steps must be between 1 and student_steps')
        # This changes the derivative through training samples, not the
        # frozen teacher/original anchor forward pass or geometry protocol.
        settings['gradient_steps'] = gradient_steps
    if preservation_weight is not None:
        settings['preservation_weight'] = preservation_weight
    changes = {key: {'before': getattr(cfg, key), 'after': value}
               for key, value in settings.items() if getattr(cfg, key) != value}
    for key, value in settings.items():
        setattr(cfg, key, value)
    cfg.output, cfg.prompts = str(output), str(output / 'train-prompts.jsonl')
    if protocol(cfg, read_prompts(source / 'train-prompts.jsonl')) != bundle['protocol']:
        raise ValueError('Training variant would alter the geometry protocol')

    # Reserve the destination atomically; never replace even an empty directory.
    # A failed copy is removed only by this invocation, before it can be run.
    output.parent.mkdir(parents=True, exist_ok=True)
    output.mkdir()
    try:
        for name, checksum in bundle['hashes'].items():
            if name in ('resolved-config.json', 'request.json', 'geometry.complete'):
                continue
            destination = output / name
            destination.parent.mkdir(parents=True, exist_ok=True)
            if link_inputs and (name.endswith('.pt') or name.startswith('data/images/')):
                try:
                    os.link(source / name, destination)
                except OSError as error:
                    import errno
                    if error.errno not in (errno.EXDEV, errno.EPERM, errno.EACCES, errno.ENOTSUP):
                        raise
                    shutil.copyfile(source / name, destination)
            else:
                shutil.copyfile(source / name, destination)
            if digest(destination) != checksum:
                raise ValueError(f'Source changed while copying: {name}')
        request = dict(bundle['request'], config=cfg.to_dict(), updates=updates, precision=cfg.precision)
        if bundle['manifest']:
            manifest = output / 'input-manifest.jsonl'
            shutil.copyfile(bundle['manifest'], manifest)
            if digest(manifest) != read_json(output / 'data/selection.json')['request']['manifest_sha256']:
                raise ValueError('Original input manifest changed while copying')
            request['manifest'] = str(manifest)
        write_json(output / 'resolved-config.json', cfg.to_dict())
        write_json(output / 'request.json', request)
        (output / 'geometry.complete').touch()
        frozen = inspect_bundle(output)['hashes']
        if bundle['manifest']:
            frozen['input-manifest.jsonl'] = digest(output / 'input-manifest.jsonl')
        write_json(output / 'training-variant.json', dict(
            version=1, source=str(source), output=str(output),
            created_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
            changes=changes, protocol_hash=fingerprint(bundle['protocol']),
            source_sha256=bundle['hashes'], frozen_sha256=frozen,
            initialization='Fresh adapter and optimizer; no source training state is copied.',
            input_storage='immutable hardlinks where supported' if link_inputs else 'copies',
        ))
        write_json(output / 'status.json', dict(status='ready_for_training', source=str(source)))
    except BaseException:
        shutil.rmtree(output)
        raise
    return output


def validate_variant(output):
    output = Path(output).resolve()
    metadata = read_json(output / 'training-variant.json')
    if metadata.get('version') != 1 or metadata.get('output') != str(output):
        raise ValueError('Variant metadata does not describe this output directory')
    for name, checksum in metadata['frozen_sha256'].items():
        if digest(checked_file(output, name)) != checksum:
            raise ValueError(f'Frozen variant input changed: {name}')
    bundle = inspect_bundle(output)
    if not set(bundle['hashes']).issubset(metadata['frozen_sha256']):
        raise ValueError('Variant metadata is missing frozen input hashes')
    if fingerprint(bundle['protocol']) != metadata['protocol_hash']:
        raise ValueError('Variant protocol hash changed')
    if Config(**bundle['request']['config']).to_dict() != bundle['config'].to_dict():
        raise ValueError('Variant request and resolved config differ')
    return bundle


def experiment_arguments(output, *, bundle=None, stop_after_updates=None):
    """Reconstruct the exact public CLI request accepted by experiment.run."""
    output = Path(output).resolve()
    bundle = validate_variant(output) if bundle is None else bundle
    request = bundle['request']
    args = ['--config', str(output / 'resolved-config.json'), '--output', str(output), '--resume']
    for key in ('train_pairs', 'eval_pairs', 'eval_samples', 'updates', 'precision', 'max_rows'):
        args.extend(['--' + key.replace('_', '-'), str(request[key])])
    if request['manifest']:
        args.extend(['--manifest', request['manifest'], '--images', request['images']])
    if request['allow_unlabeled']:
        args.append('--allow-unlabeled')
    if stop_after_updates is not None:
        positive_integer(stop_after_updates, 'stop_after_updates')
        if stop_after_updates > bundle['config'].updates:
            raise ValueError('stop_after_updates cannot exceed the saved update budget')
        # Execution cap only: the immutable request/config retains its full
        # budget so continuation restores the same adapter, Adam and RNG state.
        args.extend(['--stop-after-updates', str(stop_after_updates)])
    return args


def validate_tensor_banks(output, bundle):
    """Executed only inside the configured training environment, before training."""
    import torch

    def same_tensor(value, expected):
        return (isinstance(value, torch.Tensor) and value.dtype == expected.dtype
                and torch.equal(value, expected))

    def finite_tensor(value, shape):
        return (isinstance(value, torch.Tensor) and tuple(value.shape) == shape
                and torch.isfinite(value).all())

    geometry = torch.load(output / 'geometry.pt', map_location='cpu', weights_only=True)
    bank = torch.load(output / 'comparison-features.pt', map_location='cpu', weights_only=True)
    spec = bundle['protocol']
    if geometry.get('protocol') != spec or geometry.get('protocol_hash') != fingerprint(spec):
        raise ValueError('Geometry tensor bank has a different embedded protocol')
    mask = torch.tensor([row['split'] == 'train' for row in bundle['comparisons']])
    if not same_tensor(bank.get('train_mask'), mask):
        raise ValueError('Comparison feature bank has a different train/held-out order')
    cfg = bundle['config']
    u = geometry.get('U')
    if not isinstance(u, torch.Tensor) or u.ndim != 2 or u.shape[1] != cfg.rank or not torch.isfinite(u).all():
        raise ValueError('Invalid geometry subspace')
    dimension = u.shape[0]
    shapes = {'features': (len(mask), cfg.teacher_samples, dimension),
              'gradients': (len(mask), cfg.teacher_samples, dimension),
              'scores': (len(mask), cfg.teacher_samples), 'roots': (len(mask), cfg.rank, cfg.rank)}
    for key, shape in shapes.items():
        if not finite_tensor(bank.get(key), shape):
            raise ValueError(f'Invalid comparison feature bank: {key}')
    balanced = cfg.geometry_anchors in ('balanced', 'balanced_fill')
    gradient_key = 'anchor_gradients' if balanced else 'gradients'
    if balanced:
        anchors = bank.get(gradient_key)
        anchor_count = cfg.geometry_anchor_total if cfg.geometry_anchors == 'balanced_fill' else 2 * cfg.anchors_per_source
        if not finite_tensor(anchors, (len(mask), anchor_count, dimension)):
            raise ValueError('Invalid balanced geometry anchor bank')
    if cfg.variable_teacher_samples:
        counts = torch.tensor([len(row['images']) for row in bundle['comparisons']], dtype=torch.long)
        if bool(((counts < cfg.min_teacher_samples) | (counts > cfg.teacher_samples)).any()):
            raise ValueError('Variable teacher counts are outside the configured bounds')
        if not same_tensor(bank.get('teacher_counts'), counts) or not same_tensor(geometry.get('teacher_counts'), counts[mask]):
            raise ValueError('Variable teacher counts differ from the frozen manifest')
        expected_mask = torch.arange(cfg.teacher_samples)[None, :] < counts[:, None]
        if (not same_tensor(bank.get('teacher_mask'), expected_mask)
                or not same_tensor(geometry.get('teacher_mask'), expected_mask[mask])):
            raise ValueError('Variable teacher mask differs from the frozen manifest')
        for key in ('features', 'gradients', 'scores'):
            if torch.count_nonzero(bank[key][~expected_mask]):
                raise ValueError('Variable teacher padding must be zero')
        if cfg.geometry_anchors == 'balanced_fill':
            if bank.get('protocol_hash') != fingerprint(spec):
                raise ValueError('Comparison feature bank has a different embedded protocol')
            original_counts = cfg.geometry_anchor_total - counts
            if (original_counts < 1).any():
                raise ValueError('Balanced-fill geometry needs positive original anchor counts')
            source_counts = torch.stack((counts, original_counts), dim=1)
            original_mask = torch.arange(int(original_counts.max()))[None, :] < original_counts[:, None]
            for values, selected in ((bank, torch.ones_like(mask)), (geometry, mask)):
                if (not same_tensor(values.get('original_counts'), original_counts[selected])
                        or not same_tensor(values.get('anchor_source_counts'), source_counts[selected])
                        or not same_tensor(values.get('original_mask'), original_mask[selected])):
                    raise ValueError('Geometry source counts/masks differ from the frozen manifest')
                if values.get('anchor_source_counts_sha256') != fingerprint(source_counts[selected].tolist()):
                    raise ValueError('Geometry source-count provenance hash changed')
            for key, shape in (('original_anchor_features', (len(mask), original_mask.shape[1], dimension)),
                               ('original_scores', tuple(original_mask.shape))):
                if not finite_tensor(bank.get(key), shape):
                    raise ValueError(f'Invalid original anchor bank: {key}')
                if torch.count_nonzero(bank[key][~original_mask]):
                    raise ValueError('Original anchor padding must be zero')
                if not same_tensor(geometry.get(key), bank[key][mask]):
                    raise ValueError(f'Geometry and comparison original anchor banks disagree: {key}')
            weights = bank.get('anchor_weights')
            if (not finite_tensor(weights, (len(mask), cfg.geometry_anchor_total))
                    or not weights.is_floating_point()):
                raise ValueError('Missing or invalid finite source-balanced anchor weights')
            expected = torch.empty_like(weights)
            for i, count in enumerate(counts.tolist()):
                expected[i, :count] = .5 / count
                expected[i, count:] = .5 / (cfg.geometry_anchor_total - count)
            if not torch.allclose(weights, expected) or not same_tensor(geometry.get('anchor_weights'), weights[mask]):
                raise ValueError('Anchor weights differ from equal source weighting')
            for i, count in enumerate(counts.tolist()):
                if not same_tensor(anchors[i, :count], bank['gradients'][i, :count]):
                    raise ValueError('Packed geometry anchors differ from the teacher gradient bank')
    for key, geometry_key in [('features', 'teacher_features'), ('scores', 'teacher_scores'),
                              (gradient_key, 'gradients'), ('roots', 'root')]:
        if not same_tensor(geometry.get(geometry_key), bank[key][mask]):
            raise ValueError(f'Geometry and comparison feature banks disagree: {key}')


def run_variant(output, *, stop_after_updates=None):
    import fcntl
    output = Path(output).resolve()
    if not (output / 'training-variant.json').is_file():
        raise ValueError('Create a validated training variant before running it')
    with (output / '.training-variant.lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError('This training variant is already running') from exc
        bundle = validate_variant(output)
        arguments = experiment_arguments(output, bundle=bundle, stop_after_updates=stop_after_updates)
        validate_tensor_banks(output, bundle)
        environment = dict(os.environ, HF_HUB_OFFLINE='1', HF_DATASETS_OFFLINE='1', PYTHONUNBUFFERED='1')
        cfg = bundle['config']
        print(f'TRAINING VARIANT: {output} (lr={cfg.learning_rate:g}, updates={cfg.updates}, '
              f'preservation_weight={cfg.preservation_weight:g}, '
              f'gradient_steps={cfg.gradient_steps}/{cfg.student_steps})', flush=True)
        return subprocess.call([sys.executable, '-u', '-m', 'distillation.experiment', *arguments],
                               cwd=REPO, env=environment)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest='action', required=True)
    create = actions.add_parser('create', help='Copy frozen geometry/data into a fresh training output')
    create.add_argument('--source', type=Path, required=True)
    create.add_argument('--output', type=Path, required=True)
    create.add_argument('--learning-rate', type=float, default=1e-5)
    create.add_argument('--updates', type=int, default=100)
    create.add_argument('--preservation-weight', type=float,
                        help='Nonnegative preservation weight; omitted preserves the source setting')
    create.add_argument('--student-batch', type=int, help='Student images per prompt; keeps frozen geometry')
    create.add_argument('--ot-sample-policy', choices=('fixed', 'match_teacher', 'all_teachers'),
                        help='all_teachers uses every real target with the requested student batch')
    create.add_argument('--teacher-batch', type=int, help='Targets per prompt drawn from the frozen teacher bank')
    create.add_argument('--accumulation-steps', type=int, help='Prompts accumulated per optimizer update')
    create.add_argument('--gradient-steps', type=int,
                        help='Backpropagated denoising steps, from 1 to student_steps; keeps frozen geometry')
    create.add_argument('--link-inputs', action='store_true',
                        help='Share immutable tensor/image inputs with hardlinks; copy across filesystems')
    run = actions.add_parser('run', help='Run or resume a previously created variant, offline')
    run.add_argument('output', type=Path)
    run.add_argument('--stop-after-updates', type=int,
                     help='Optional absolute benchmark cap; leaves the saved full training budget unchanged')
    args = parser.parse_args()
    if args.action == 'create':
        destination = create_variant(args.source, args.output, args.learning_rate, args.updates,
                                     preservation_weight=args.preservation_weight,
                                     student_batch=args.student_batch, teacher_batch=args.teacher_batch,
                                     accumulation_steps=args.accumulation_steps,
                                     gradient_steps=args.gradient_steps,
                                     ot_sample_policy=args.ot_sample_policy, link_inputs=args.link_inputs)
        print(f'READY FOR FRESH TRAINING: {destination}', flush=True)
        return 0
    return run_variant(args.output, stop_after_updates=args.stop_after_updates)


if __name__ == '__main__':
    raise SystemExit(main())
