"""Hash receipts for frozen geometry and exported checkpoints."""
import hashlib
import json
from pathlib import Path


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def verify_receipt(root, receipt, *, required=(), allow_missing=True):
    root = Path(root).resolve()
    path = root / receipt
    if not path.exists():
        if not allow_missing:
            raise ValueError(f'Missing required integrity receipt: {path}')
        return False  # Historical runs predate receipts; never claim these were checked.
    record = json.loads(path.read_text())
    hashes = record['sha256']
    if not set(required).issubset(hashes):
        raise ValueError(f'Incomplete integrity receipt: {path}')
    for name, expected in hashes.items():
        target = (root / name).resolve()
        if not target.is_relative_to(root) or digest(target) != expected:
            raise ValueError(f'Frozen input or checkpoint changed: {name}')
    return True


def verify_geometry_receipt(root, cfg):
    """Balanced cached geometry (protocol v2) always requires its receipt.

    Missing preparation receipts are supported only for historical geometry;
    balanced caches were introduced with receipts and cannot use that fallback.
    """
    balanced = (cfg.teacher_source == 'cached_comparisons'
                and cfg.geometry_anchors in ('balanced', 'balanced_fill'))
    strict = getattr(cfg, 'strict_numerics', False)
    verified = verify_receipt(root, 'geometry-integrity.json', required=(
        'geometry.pt', 'comparison-features.pt', 'data/comparisons.jsonl'),
        allow_missing=not (balanced or (strict and cfg.teacher_source == 'cached_comparisons')))
    if strict:
        stage = 'geometry' if cfg.teacher_source == 'cached_comparisons' else 'generated-geometry'
        verify_numerics_receipt(root, stage, cfg)
    return verified


def verify_numerics_receipt(root, stage, cfg):
    """Require recorded strict execution before reusing a strict geometry."""
    path = Path(root) / f'numerics-{stage}.json'
    if not path.is_file():
        raise ValueError(f'Missing strict numerical-policy receipt: {path}')
    record = json.loads(path.read_text())
    expected = dict(stage=stage, requested=True, precision=cfg.precision, policy_version=1, status='complete')
    if any(record.get(key) != value for key, value in expected.items()):
        raise ValueError('Strict numerical-policy receipt differs from the source configuration')
    effective = record.get('effective_at_exit', {})
    flags = dict(float32_matmul_precision='highest', cuda_matmul_allow_tf32=False,
                 cudnn_allow_tf32=False, cudnn_benchmark=False, cudnn_deterministic=True,
                 deterministic_algorithms=True, deterministic_warn_only=True,
                 sdpa_backends=dict(math=True, flash=False, efficient=False, cudnn=False))
    if any(effective.get(key) != value for key, value in flags.items()):
        raise ValueError('Strict numerical-policy receipt records inconsistent effective settings')
    return True
