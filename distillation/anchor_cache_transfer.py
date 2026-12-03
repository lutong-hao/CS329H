"""Reuse checked compact anchors when making an immutable prompt subset.

These caches are independent per-prompt SD1.5 generations and PickScore
features/gradients, not fitted geometry. H, U and Hc must still be rebuilt for
the new training set. Changing a row index changes the sampling seeds and
therefore makes that row ineligible for reuse.
"""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import tempfile

import torch

from .comparisons import _tensor_checksum, rows, sha, teacher_sample_counts
from .config import Config, fingerprint, protocol


def _sample_seed(base, prompt_id, sample_id):
    # Exact prepare.sample_seed algorithm; avoid loading diffusion models in a
    # CPU-only cache transfer process.
    key = f"{base}:comparison-original-anchor:{prompt_id}:{sample_id}".encode()
    return int.from_bytes(hashlib.sha256(key).digest()[:8], 'little') % (2**63 - 1)


def _identity(cfg, spec, comparisons, counts, index):
    count = counts[index]
    return dict(schema_version=1, protocol_hash=fingerprint(spec),
                source_counts_sha256=fingerprint(counts),
                prompt_sha256=fingerprint(comparisons[index]['prompt']),
                prompt_id=index, samples=count,
                seeds=[_sample_seed(cfg.seed, index, j) for j in range(count)])


def _load_source(root, require_protocol):
    cfg = Config.load(root / 'resolved-config.json')
    manifest = root / 'data/comparisons.jsonl'
    digest = sha(manifest)
    if cfg.teacher_source != 'cached_comparisons' or not cfg.variable_teacher_samples or cfg.geometry_anchors != 'balanced_fill':
        raise ValueError('Cache transfer requires cached variable banks with balanced_fill geometry')
    if cfg.comparison_manifest_sha256 != digest or cfg.teacher_revision != digest:
        raise ValueError('Prepared comparison manifest identity changed')
    comparisons = rows(manifest)
    if any(row.get('split') not in ('train', 'heldout') for row in comparisons):
        raise ValueError('Prepared comparisons must contain train/heldout splits')
    counts = [cfg.geometry_anchor_total - count for count in
              teacher_sample_counts(manifest, cfg.min_teacher_samples, cfg.teacher_samples)]
    spec = protocol(cfg, [row['prompt'] for row in comparisons if row['split'] == 'train'])
    protocol_path = root / 'protocol.json'
    if require_protocol and not protocol_path.is_file():
        raise ValueError('Original geometry protocol is missing; no generated cache can be authenticated')
    if protocol_path.exists() and json.loads(protocol_path.read_text()) != spec:
        raise ValueError('Saved geometry protocol changed')
    return cfg, comparisons, counts, spec


def _validated_cache(path, expected):
    try:
        value = torch.load(path, map_location='cpu', weights_only=True)
    except Exception as exc:
        raise ValueError(f'Cannot read completed anchor cache {path.name}') from exc
    if not isinstance(value, dict) or value.get('identity') != expected:
        raise ValueError(f'Anchor cache identity changed: {path.name}')
    count = expected['samples']
    hashes = value.get('generated_image_sha256')
    if (not isinstance(hashes, list) or len(hashes) != count
            or any(not isinstance(h, str) or re.fullmatch(r'[0-9a-f]{64}', h) is None for h in hashes)
            or value.get('generated_image_sha256_digest') != fingerprint(hashes)):
        raise ValueError(f'Anchor image provenance changed: {path.name}')
    for name in ('features', 'scores', 'gradients'):
        tensor = value.get(name)
        if (not isinstance(tensor, torch.Tensor) or not tensor.is_floating_point()
                or tensor.ndim < 1 or tensor.shape[0] != count
                or not torch.isfinite(tensor).all()
                or value.get('tensor_sha256', {}).get(name) != _tensor_checksum(tensor)):
            raise ValueError(f'Anchor tensor checksum or values changed: {path.name}/{name}')
    if (value['features'].ndim != 2 or value['features'].shape[1] < 1
            or value['gradients'].shape != value['features'].shape
            or value['scores'].shape != (count,)):
        raise ValueError(f'Anchor tensor dimensions changed: {path.name}')
    return value


def _atomic_write(path, value, tensor=False):
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, name = tempfile.mkstemp(prefix='.' + path.name + '-', suffix='.tmp', dir=path.parent)
    try:
        with os.fdopen(descriptor, 'wb') as stream:
            if tensor:
                torch.save(value, stream)
            else:
                stream.write((json.dumps(value, indent=2) + '\n').encode())
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(name, path)
    finally:
        if os.path.exists(name):
            os.unlink(name)


def transfer_anchor_cache(source_root, destination_root, prompt_id_map):
    """Copy compatible completed cache files and return a provenance summary.

    ``prompt_id_map`` maps original manifest row indices to destination row
    indices and must cover the complete destination. Missing atomic ``.pt``
    files are expected after cancellation; malformed completed files fail
    closed. Repeating this call validates and preserves existing copies.
    """
    source, destination = Path(source_root).resolve(), Path(destination_root).resolve()
    if source == destination:
        raise ValueError('A subset requires a different destination directory')
    if not destination.is_dir():
        raise ValueError('Prepare destination data/configuration before transferring anchors')
    for name in ('geometry.complete', 'geometry.complete.json', 'geometry.pt', 'comparison-features.pt'):
        if (destination / name).exists():
            raise ValueError('Destination geometry already exists; transfer only into fresh prepared inputs')
    # The caller must stop the source geometry writer first. The destination
    # lock also prevents two migration processes from racing each other.
    with (destination / '.anchor-cache-transfer.lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise ValueError('Another anchor transfer is active') from exc
        old_cfg, old_rows, old_counts, old_spec = _load_source(source, True)
        new_cfg, new_rows, new_counts, new_spec = _load_source(destination, False)
        # Accumulation controls optimizer updates, never the per-prompt anchor
        # generations or their feature/gradient tensors. Its value may change
        # with the smaller training plan while sampler settings remain fixed.
        data_fields = {'output', 'prompts', 'comparison_manifest_sha256', 'teacher_revision',
                       'updates', 'accumulation_steps'}
        if ({k: v for k, v in old_cfg.to_dict().items() if k not in data_fields}
                != {k: v for k, v in new_cfg.to_dict().items() if k not in data_fields}):
            raise ValueError('Generation/feature/configuration policy differs; anchors cannot be transferred')
        if (not isinstance(prompt_id_map, dict) or not prompt_id_map
                or any(type(i) is not int or type(j) is not int for i, j in prompt_id_map.items())
                or set(prompt_id_map.values()) != set(range(len(new_rows)))
                or len(prompt_id_map) != len(new_rows)
                or any(i < 0 or i >= len(old_rows) for i in prompt_id_map)):
            raise ValueError('Prompt map must uniquely cover every destination row with valid source indices')
        # Validate the entire mapping before copying anything. Image paths may
        # change, but selected image IDs, bytes and ordering must not.
        for old_id, new_id in prompt_id_map.items():
            for field in ('prompt', 'split', 'uids', 'image_sha256', 'generators'):
                if field not in old_rows[old_id] or old_rows[old_id][field] != new_rows[new_id].get(field):
                    raise ValueError(f'Selected prompt/teacher image identity changed: {old_id}/{field}')
            if old_counts[old_id] != new_counts[new_id]:
                raise ValueError('Original anchor sample count changed')
        transfer_request = dict(schema_version=1,
            source_manifest_sha256=old_cfg.comparison_manifest_sha256,
            destination_manifest_sha256=new_cfg.comparison_manifest_sha256,
            source_protocol_sha256=fingerprint(old_spec),
            destination_protocol_sha256=fingerprint(new_spec),
            prompt_id_map_sha256=fingerprint(sorted(prompt_id_map.items())))
        receipt_path = destination / 'anchor-cache-transfer.json'
        if receipt_path.exists() and json.loads(receipt_path.read_text()).get('request') != transfer_request:
            raise ValueError('Existing transfer receipt belongs to a different subset')
        transferred, skipped = [], []
        source_cache = source / 'geometry-anchors/original-compact'
        destination_cache = destination / 'geometry-anchors/original-compact'
        dimension = None
        for old_id, new_id in sorted(prompt_id_map.items(), key=lambda pair: pair[1]):
            expected_old = _identity(old_cfg, old_spec, old_rows, old_counts, old_id)
            expected_new = _identity(new_cfg, new_spec, new_rows, new_counts, new_id)
            pair = dict(source_prompt_id=old_id, destination_prompt_id=new_id,
                        split=new_rows[new_id]['split'])
            if expected_old['seeds'] != expected_new['seeds']:
                skipped.append(dict(pair, reason='sampling_seeds_changed'))
                continue
            old_path = source_cache / f'{old_id:06d}.pt'
            new_path = destination_cache / f'{new_id:06d}.pt'
            if not old_path.exists():
                if new_path.exists():
                    raise ValueError('Source cache disappeared after a previous transfer')
                skipped.append(dict(pair, reason='source_cache_not_completed'))
                continue
            before = sha(old_path)
            value = _validated_cache(old_path, expected_old)
            if sha(old_path) != before:
                raise ValueError('Source cache changed during transfer; stop its writer first')
            width = value['features'].shape[1]
            if dimension is not None and dimension != width:
                raise ValueError('Original anchor feature dimension differs between prompts')
            dimension = width
            provenance = dict(transfer_request, **pair, source_cache_sha256=before,
                source_identity_sha256=fingerprint(expected_old),
                destination_identity_sha256=fingerprint(expected_new),
                generated_image_sha256_digest=value['generated_image_sha256_digest'],
                tensor_sha256=value['tensor_sha256'],
                note='Only dataset identity is rebound. Generated tensors and seeds are unchanged. Refit all geometry.')
            if new_path.exists():
                copied = _validated_cache(new_path, expected_new)
                if (copied.get('cache_transfer') != provenance
                        or copied['tensor_sha256'] != value['tensor_sha256']
                        or copied['generated_image_sha256'] != value['generated_image_sha256']):
                    raise ValueError('Existing destination cache differs from this migration')
            else:
                copied = dict(value, identity=expected_new, cache_transfer=provenance)
                _atomic_write(new_path, copied, tensor=True)
            transferred.append(dict(pair, samples=expected_new['samples'],
                source_cache_sha256=before, destination_cache_sha256=sha(new_path)))
        report = dict(schema_version=1, status='complete', request=transfer_request,
            reused_prompts=len(transferred), reused_samples=sum(r['samples'] for r in transferred),
            missing_prompts=sum(r['reason'] == 'source_cache_not_completed' for r in skipped),
            changed_seed_prompts=sum(r['reason'] == 'sampling_seeds_changed' for r in skipped),
            feature_dimension=dimension, transferred=transferred, skipped=skipped,
            geometry_recomputed=False,
            limitations=['Image RGB tensors were not persisted; their recorded hashes and digest are checked.',
                         'H, U and Hc must be rebuilt using only the destination training subset.'])
        _atomic_write(receipt_path, report)
        return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', required=True)
    parser.add_argument('--destination', required=True)
    parser.add_argument('--prompt-id-map', required=True, help='JSON object mapping source row indices to destination row indices')
    args = parser.parse_args()
    mapping = json.loads(Path(args.prompt_id_map).read_text())
    result = transfer_anchor_cache(args.source, args.destination, {int(i): j for i, j in mapping.items()})
    print(json.dumps({key: value for key, value in result.items() if key not in ('transferred', 'skipped')}, indent=2))


if __name__ == '__main__':
    main()
