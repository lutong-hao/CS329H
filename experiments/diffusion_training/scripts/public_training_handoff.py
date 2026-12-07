#!/usr/bin/env python3
"""Capture bounded training evidence privately, then create a sanitized public bundle.

Capture is standalone Python stdlib and can run on the cluster. It never reads
model weights, tensor banks, image caches, credential files, or symlink targets.
Only explicitly named runs under output/ and logs under logs/ are considered.
Package runs locally from this repository and imports the existing Redactor.

Example (connection details are deliberately omitted):
  python3 scripts/public_training_handoff.py capture --repo . \\
    --run RUN_NAME --run RUN_NAME-benchmark-evaluation --run experiment-timings \\
    --log TRAIN_LOG.out --destination output/private-handoff/capture-new --tar
  # Download that .tar.gz and extract it under ignored output/private-handoff/.
  python3 scripts/public_training_handoff.py package \\
    --snapshot output/private-handoff/capture-new --destination results/handoff-new

Both commands refuse existing destinations. Running runs are point-in-time
snapshots, not completed experiments; an incomplete final JSONL record can be
omitted, with exact prefix provenance. Missing/omitted artifacts remain explicit.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import fnmatch
from functools import lru_cache
import getpass
import gzip
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import socket
import stat
import tarfile


MIB = 1024 ** 2
REPORT_NAMES = frozenset((
    'summary.json', 'summary.md', 'report.json', 'status.json', 'request.json',
    'config.json', 'resolved-config.json', 'train-config.json', 'environment.json',
    'protocol.json', 'prepared-models.json', 'initialization.json',
    'trainable-parameters.json', 'train-execution.json', 'training-variant.json',
    'train.jsonl', 'training.csv', 'evaluation.jsonl', 'fixed-evaluation.jsonl',
    'amp-retries.jsonl', 'stages.jsonl', 'stages.json', 'latest-checkpoint.txt',
    'trajectory.json', 'trajectory-request.json', 'evaluation-contract.json',
    'numerics-geometry.json', 'numerics-training.json', 'selection.json',
    'anchor-cache-transfer.json', 'public-preflight.json', 'checkpoint-roundtrip.json',
    'input-manifest.jsonl', 'train-prompts.jsonl', 'heldout-prompts.jsonl', 'comparisons.jsonl',
    'preferences.jsonl', 'subset-prompt-map.jsonl',
))
REPORT_PATTERNS = ('*-report.json', '*-integrity.json', '*-provenance.json',
                   '*-config.json', '*-diagnostics.json', '*-runtime.json', 'numerics-*.json')
LOG_NAMES = frozenset(('train.log', 'evaluate.log', 'geometry.log', 'prepare.log', 'report.log'))
FIGURES = frozenset(('metrics.png', 'metrics.pdf', 'training-curves.png', 'training-curves.pdf'))
BLOCKED_DIRS = frozenset(('cache', '.cache', 'images', 'preview', 'samples', 'wandb',
    'geometry-cache', 'anchor-cache', 'original-anchor-cache', 'teacher-cache',
    'model-cache', 'models', '.git', '.venv', '.wandb-venv', 'private-handoff', 'parent-provenance'))
WEIGHTS = frozenset(('.pt', '.pth', '.safetensors', '.bin', '.npy', '.npz', '.ckpt'))
SECRET_KEYS = frozenset(('apikey', 'wandbapikey', 'hftoken', 'accesstoken', 'authtoken',
    'token', 'password', 'authorization', 'secret', 'secretkey', 'privatekey', 'credentials'))
IDENTITY_KEYS = frozenset(('geometryjobid', 'watcherjobid', 'oldjobid', 'userid', 'groupid',
    'partition', 'slurmpartition', 'wandbentity'))
SECRET_TEXT = re.compile(r'(?i)\b(?:api[_-]?key|wandb_api_key|hf_token|access[_-]?token|'
    r'auth[_-]?token|password|authorization|secret[_-]?key)\s*[=:]\s*[\"\']?[^\s\"\',}]+')
TOKEN_TEXT = re.compile(r'\b(?:hf_[A-Za-z0-9]{20,}|(?:ghp|github_pat)_[A-Za-z0-9_]{20,}|sk-[A-Za-z0-9_-]{20,})\b')


def utc():
    return datetime.now(timezone.utc).isoformat()


def digest(data):
    return hashlib.sha256(data).hexdigest()


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')


def relative_name(value):
    if (not isinstance(value, str) or not value or '\\' in value
            or any(c in value for c in '\x00\n\r') or value.startswith('/')
            or any(part in ('', '.', '..') for part in value.split('/'))):
        raise ValueError('Expected a safe relative path: ' + repr(value))
    return PurePosixPath(value)


def safe_path(root, relative):
    relative = relative_name(str(relative))
    current = Path(root)
    for parent in (current, *current.parents):
        if parent.is_symlink():
            raise ValueError('Symlink ancestor is not allowed: ' + str(parent))
    for part in relative.parts:
        current = current / part
        if current.is_symlink():
            raise ValueError('Symlinks are not allowed: ' + str(current))
    return current


def normalized(key):
    return re.sub('[^a-z0-9]', '', str(key).lower())


def has_secret_value(value):
    if isinstance(value, dict):
        return any((normalized(key) in SECRET_KEYS and item not in (None, '', False))
                   or has_secret_value(item) for key, item in value.items())
    if isinstance(value, list):
        return any(has_secret_value(item) for item in value)
    return isinstance(value, str) and bool(SECRET_TEXT.search(value) or TOKEN_TEXT.search(value))


def allowed(relative, *, timing=False, figures=False):
    path = PurePosixPath(relative)
    if any(part in BLOCKED_DIRS or part.startswith('.') for part in path.parts):
        return False
    name = path.name
    if name in FIGURES:
        return figures
    if name in REPORT_NAMES or name in LOG_NAMES or any(fnmatch.fnmatchcase(name, pattern) for pattern in REPORT_PATTERNS):
        return True
    # time_command writes per-invocation JSON records with generated filenames.
    return timing and path.suffix == '.json'


def jsonl_prefix(data):
    """Keep bytes unchanged except a final malformed, unterminated record."""
    lines = data.splitlines(keepends=True)
    complete, records = [], 0
    for index, line in enumerate(lines):
        if not line.strip():
            complete.append(line)
            continue
        try:
            value = json.loads(line)
        except (ValueError, UnicodeDecodeError):
            if index == len(lines) - 1 and not line.endswith((b'\n', b'\r')):
                return b''.join(complete), records, len(line)
            raise ValueError('Malformed JSONL record before an incomplete final line')
        if has_secret_value(value):
            raise ValueError('Credential-like content excluded')
        complete.append(line)
        records += 1
    return data, records, 0


def snapshot_file(source, destination, max_bytes):
    # O_NOFOLLOW and regular-file fstat also reject a final-component symlink
    # swapped in after the directory inventory. Ancestors are checked separately.
    descriptor = os.open(source, os.O_RDONLY | getattr(os, 'O_NOFOLLOW', 0))
    with os.fdopen(descriptor, 'rb') as stream:
        before = os.fstat(stream.fileno())
        if not stat.S_ISREG(before.st_mode) or before.st_size > max_bytes:
            raise ValueError('Not a bounded regular artifact')
        data = stream.read(before.st_size)
        after = os.fstat(stream.fileno())
    record = dict(original_bytes=before.st_size, original_mtime_ns=before.st_mtime_ns,
                  after_bytes=after.st_size, after_mtime_ns=after.st_mtime_ns,
                  source_changed_during_read=(before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns))
    if len(data) != before.st_size:
        raise ValueError('Source shrank during capture; retry a new snapshot')
    suffix = source.suffix.lower()
    if suffix == '.jsonl':
        data, records, omitted = jsonl_prefix(data)
        record.update(jsonl_records=records, incomplete_final_record_bytes_omitted=omitted,
                      snapshot_is_prefix=bool(omitted or record['source_changed_during_read']))
    elif suffix == '.json':
        if has_secret_value(json.loads(data)):
            raise ValueError('Credential-like content excluded')
    elif suffix not in ('.png', '.pdf'):
        text = data.decode('utf-8')
        if SECRET_TEXT.search(text) or TOKEN_TEXT.search(text) or '-----BEGIN PRIVATE KEY-----' in text:
            raise ValueError('Credential-like content excluded')
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_bytes(data)
    record.update(snapshot_bytes=len(data), snapshot_sha256=digest(data))
    if not record.get('snapshot_is_prefix') and not record['source_changed_during_read']:
        record['original_sha256'] = record['snapshot_sha256']
    return record


def capture(repo, runs, logs, destination, *, max_file_bytes=20*MIB, max_total_bytes=100*MIB,
            figures=False, make_tar=False):
    repo = Path(repo).resolve()
    destination = Path(os.path.abspath(destination))
    private_root = safe_path(repo, 'output/private-handoff')
    if not destination.is_relative_to(private_root) or destination == private_root:
        raise ValueError('Private snapshots must be fresh directories under repo/output/private-handoff/')
    destination = safe_path(private_root, str(destination.relative_to(private_root)))
    if max_file_bytes <= 0 or max_total_bytes <= 0:
        raise ValueError('Capture limits must be positive')
    if not runs and not logs:
        raise ValueError('Select at least one run or log explicitly')
    if len(set(runs)) != len(runs) or len(set(logs)) != len(logs):
        raise ValueError('Duplicate requested paths')
    sources = []
    for name in runs:
        relative_name(name)
        if any(part in BLOCKED_DIRS or part.startswith('.') for part in PurePosixPath(name).parts):
            raise ValueError('Disallowed run path: ' + name)
        sources.append(('output/' + name, safe_path(repo, 'output/' + name), PurePosixPath(name).parts[0] == 'experiment-timings'))
    for name in logs:
        relative_name(name)
        if PurePosixPath(name).suffix not in ('.out', '.err', '.log', '.txt'):
            raise ValueError('Explicit log must have .out/.err/.log/.txt extension')
        sources.append(('logs/' + name, safe_path(repo, 'logs/' + name), False))
    destination.mkdir(parents=True, exist_ok=False)
    manifest = dict(schema_version=1, captured_utc=utc(), source_repo=str(repo),
        private_identity_hints=[getpass.getuser(), socket.gethostname()], requested_runs=runs,
        requested_logs=logs, files=[], omitted=[], errors=[], total_snapshot_bytes=0,
        limits=dict(per_file_bytes=max_file_bytes, total_bytes=max_total_bytes),
        policy='Selected lightweight evidence only; weights/images/credentials excluded; symlinks not followed; running files are point-in-time snapshots.',
        verification='SHA256 covers snapshot bytes. Original hashes only for complete stable reads. Stat metadata alone is not a transactional filesystem snapshot.')

    def omit(path, reason, info=None):
        entry = dict(source_relative_path=path, reason=reason)
        if info is not None:
            entry['bytes'] = info.st_size
        manifest['omitted'].append(entry)

    def visit(source, relative, timing=False, explicit_log=False):
        try:
            info = source.lstat()
        except FileNotFoundError:
            manifest['errors'].append(dict(path=relative, reason='missing'))
            return
        if stat.S_ISLNK(info.st_mode):
            omit(relative, 'symlink not followed')
            return
        if stat.S_ISDIR(info.st_mode):
            if source.name in BLOCKED_DIRS or source.name.startswith('.'):
                omit(relative, 'image/model/private cache subtree not traversed')
                return
            for child in sorted(source.iterdir()):
                visit(child, relative + '/' + child.name, timing)
            return
        if not stat.S_ISREG(info.st_mode):
            omit(relative, 'not a regular file')
            return
        if not explicit_log and not allowed(relative, timing=timing, figures=figures):
            omit(relative, 'model/tensor size inventory only' if source.suffix.lower() in WEIGHTS else 'not an allowlisted report', info)
            return
        remaining = max_total_bytes - manifest['total_snapshot_bytes']
        if info.st_size > min(max_file_bytes, remaining):
            omit(relative, 'per-file or total capture limit', info)
            return
        try:
            safe_path(repo, relative)
            item = snapshot_file(source, destination / relative, min(max_file_bytes, remaining))
        except (OSError, ValueError, UnicodeDecodeError) as error:
            manifest['errors'].append(dict(path=relative, reason=str(error)))
            return
        item.update(path=relative, source_relative_path=relative)
        manifest['files'].append(item)
        manifest['total_snapshot_bytes'] += item['snapshot_bytes']

    for relative, source, timing in sources:
        visit(source, relative, timing, explicit_log=relative.startswith('logs/'))
    manifest['run_statuses'] = {}
    for name in runs:
        path = destination / 'output' / name / 'status.json'
        manifest['run_statuses'][name] = json.loads(path.read_text()).get('status', 'unknown') if path.is_file() else 'unavailable'
    manifest['finished_utc'] = utc()
    manifest['collection_status'] = 'partial' if manifest['errors'] or any(item.get('snapshot_is_prefix') or item['source_changed_during_read'] for item in manifest['files']) else 'captured_selected_files'
    write_json(destination / 'capture-manifest.json', manifest)
    if make_tar:
        archive = destination.with_name(destination.name + '.tar.gz')
        with tarfile.open(archive, 'x:gz') as stream:
            for item in manifest['files']:
                stream.add(destination / item['path'], arcname=destination.name + '/' + item['path'], recursive=False)
            stream.add(destination / 'capture-manifest.json', arcname=destination.name + '/capture-manifest.json', recursive=False)
    return manifest


def package(snapshot, destination, *, repo=None, redact_literals=(), gzip_over_bytes=5*MIB):
    # Deliberately local-only import: capture needs no repo or third-party imports.
    try:
        from .artifact_privacy import Redactor, identity_key, JOB_ID_KEYS, HOST_KEYS, ACCOUNT_KEYS
    except ImportError:
        from artifact_privacy import Redactor, identity_key, JOB_ID_KEYS, HOST_KEYS, ACCOUNT_KEYS
    snapshot, destination = Path(snapshot).resolve(), Path(os.path.abspath(destination))
    if destination.is_relative_to(snapshot):
        raise ValueError('Public bundle must be outside the untouched private snapshot')
    safe_path(snapshot.parent, snapshot.name)
    safe_path(destination.parent, destination.name)
    original_manifest = safe_path(snapshot, 'capture-manifest.json').read_bytes()
    manifest = json.loads(original_manifest)
    redactor = Redactor(Path(manifest['source_repo']), Path(manifest['source_repo']).parent)
    literals = set(redact_literals) | set(manifest.get('private_identity_hints', []))
    identity_keys = IDENTITY_KEYS | JOB_ID_KEYS | HOST_KEYS | ACCOUNT_KEYS

    def text(value):
        value = redactor.text(value)
        value = re.sub(r'/(?:sailhome|u)/[^/\s\"\'<>`]+', '/LOCAL_HOME', value)
        value = re.sub(r'https?://[^\s/]+/(?:wandb/)?[^\s]+/runs/[^\s)]+', 'PRIVATE_RUN_URL', value)
        value = re.sub(r'(?i)(--(?:account|partition)=)[A-Za-z0-9_.-]+', r'\1ACCOUNT', value)
        value = re.sub(r'(?i)(\b(?:UserId|GroupId|Account|Partition)=)[^\s]+', r'\1PRIVATE_ID', value)
        value = re.sub(r'(?i)(\b(?:geometry|benchmark|DPO benchmark|checkpoint-\d+ evaluation|timing coordinator|benchmark coordinator):\s*)\d+', r'\1JOB_ID', value)
        value = re.sub(r'(?i)(\bafter(?:ok|any):)\d+(?::\d+)*', r'\1JOB_ID', value)
        value = re.sub(r'(?i)(\b(?:training|checkpoint-evaluation)-)\d+(?=\.json\b)', r'\1JOB_ID', value)
        for private in sorted(literals, key=len, reverse=True):
            if len(private) >= 3:
                value = re.sub(r'(?<![A-Za-z0-9])' + re.escape(private) + r'(?![A-Za-z0-9])', 'PRIVATE_ID', value)
        if repo is not None:
            value = value.replace(str(Path(repo).resolve()), 'input:repo')
        return value

    # Numeric evaluation records repeat a small vocabulary of keys millions of
    # times. Bound this cache to keys only, rather than retaining large values.
    key_text = lru_cache(maxsize=4096)(text)

    def value(item, parent=''):
        if isinstance(item, dict):
            result = {}
            for key, child in item.items():
                name = identity_key(key)
                public_key = key_text(key) if isinstance(key, str) else key
                if public_key in result:
                    raise ValueError('Dictionary key collision after privacy redaction: ' + repr(public_key))
                if name in SECRET_KEYS:
                    result[public_key] = 'REDACTED'
                elif name in identity_keys or (name == 'id' and parent == 'submitted_jobs'):
                    result[public_key] = 'PRIVATE_ID'
                else:
                    result[public_key] = value(child, key)
            return result
        if isinstance(item, list):
            return [value(child, parent) for child in item]
        return text(item) if isinstance(item, str) else item

    def numbers(item, parent=''):
        if isinstance(item, dict):
            return {(key_text(key) if isinstance(key, str) else key): numbers(child, key) for key, child in item.items()
                    if identity_key(key) not in identity_keys | SECRET_KEYS
                    and not (identity_key(key) == 'id' and parent == 'submitted_jobs')}
        if isinstance(item, list):
            return [numbers(child, parent) for child in item]
        return item if isinstance(item, (int, float, bool)) else None

    destination.mkdir(parents=True, exist_ok=False)
    public = dict(schema_version=1, captured_utc=manifest['captured_utc'], packaged_utc=utc(),
        private_capture_manifest_sha256=digest(original_manifest), collection_status=manifest['collection_status'],
        run_statuses=value(manifest['run_statuses']),
        files=[], omitted=value(manifest['omitted']), errors=value(manifest['errors']),
        limits=manifest['limits'],
        policy='Sanitized lightweight snapshot; model/optimizer weights, image banks and credentials are excluded. Numeric experiment data are preserved; identity metadata may be replaced.',
        verification=manifest['verification'])
    log_index = timing_index = 0
    for record in manifest['files']:
        path = safe_path(snapshot, record['path'])
        data = path.read_bytes()
        if digest(data) != record['snapshot_sha256'] or len(data) != record['snapshot_bytes']:
            raise ValueError('Snapshot hash/size mismatch: ' + record['path'])
        relative = record['path']
        if relative.startswith('logs/'):
            log_index += 1
            relative = f'scheduler-logs/log-{log_index:03d}' + path.suffix
        else:
            relative = str(PurePosixPath(relative).relative_to('output'))
            if relative.startswith('experiment-timings/'):
                timing_index += 1
                relative = str(PurePosixPath(relative).parent / f'timing-{timing_index:03d}.json')
        relative = text(relative)
        checked = False
        if path.suffix in ('.json', '.jsonl'):
            before = json.loads(data) if path.suffix == '.json' else [json.loads(line) for line in data.splitlines() if line.strip()]
            after = value(before)
            if numbers(before) != numbers(after):
                raise ValueError('Numeric experiment values changed: ' + relative)
            checked = True
            rendered = json.dumps(after, indent=2, allow_nan=False) + '\n' if path.suffix == '.json' else ''.join(json.dumps(row, allow_nan=False) + '\n' for row in after)
            data = rendered.encode()
        elif path.suffix not in ('.png', '.pdf'):
            data = text(data.decode()).encode()
        if path.suffix not in ('.png', '.pdf') and (SECRET_TEXT.search(data.decode()) or TOKEN_TEXT.search(data.decode())):
            raise ValueError('Credential-like text remains after redaction: ' + relative)
        redacted_sha256, redacted_bytes = digest(data), len(data)
        compressed = bool(gzip_over_bytes and len(data) > gzip_over_bytes and path.suffix in ('.json', '.jsonl'))
        if compressed:
            data = gzip.compress(data, mtime=0)
            relative += '.gz'
        target = safe_path(destination, relative)
        if target.exists():
            raise ValueError('Public path collision: ' + relative)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
        entry = value(record)
        entry.update(path=relative, public_sha256=digest(data), public_bytes=len(data),
                     private_snapshot_sha256=record['snapshot_sha256'], redacted=redacted_sha256 != record['snapshot_sha256'],
                     compression='gzip' if compressed else 'none',
                     redacted_uncompressed_sha256=redacted_sha256, redacted_uncompressed_bytes=redacted_bytes,
                     numeric_experiment_fields_verified=checked)
        public['files'].append(entry)
    write_json(destination / 'manifest.json', public)
    lines = ['# Training diagnostic evidence', '',
        f"Snapshot captured: {manifest['captured_utc']}. Collection: {manifest['collection_status']}.", '',
        'This bundle contains recorded reports, configurations, training/evaluation traces, and selected logs. '
        'A running status or partial JSONL prefix is a point-in-time observation, not a completed run. '
        'Weights, optimizer states, image banks, and private connection details are excluded.', '',
        '| Run | Recorded status |', '|---|---|']
    lines.extend(f'| {name} | {status} |' for name, status in public['run_statuses'].items())
    lines += ['', 'See `manifest.json` for public and private-snapshot hashes, omissions, size limits, '
        'source-stat changes, and partial-record provenance. Original experiment fingerprints still '
        'refer to private original inputs; sanitized configurations are evidence, not directly runnable replacements.', '',
        'Large JSON/JSONL files are losslessly gzip-compressed after redaction. Read them with '
        '`gzip.open(path, "rt")` in Python, or `gzip -dc FILE.jsonl.gz`. The manifest separately records '
        'compressed public hashes and redacted uncompressed hashes and sizes.', '',
        'PickScore is an automatic reward. These development evaluations do not measure independent human preference. '
        'Clipping frequency alone does not establish optimizer failure; compare component gradients, actual parameter updates, '
        'and losses before/after a fixed-batch update.', '']
    (destination / 'README.md').write_text('\n'.join(lines))
    return public


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest='action', required=True)
    collect = commands.add_parser('capture', help='Cluster-side stdlib snapshot; no SSH operation is performed')
    collect.add_argument('--repo', type=Path, default=Path.cwd())
    collect.add_argument('--run', action='append', default=[], help='Explicit relative path under output/; repeat as needed')
    collect.add_argument('--log', action='append', default=[], help='Explicit relative filename under logs/; repeat as needed')
    collect.add_argument('--destination', type=Path, required=True)
    collect.add_argument('--max-file-mib', type=float, default=20)
    collect.add_argument('--max-total-mib', type=float, default=100)
    collect.add_argument('--figures', action='store_true', help='Include allowlisted diagnostic charts, never generated sample images')
    collect.add_argument('--tar', action='store_true', help='Also write an adjacent tar.gz containing only the selected snapshot')
    publish = commands.add_parser('package', help='Local sanitized public copy; private snapshot is untouched')
    publish.add_argument('--snapshot', type=Path, required=True)
    publish.add_argument('--destination', type=Path, required=True)
    publish.add_argument('--repo', type=Path, default=Path(__file__).resolve().parents[1])
    publish.add_argument('--redact-literal', action='append', default=[], help='Additional private identity string to remove')
    publish.add_argument('--gzip-over-mib', type=float, default=5,
        help='Losslessly compress sanitized JSON/JSONL larger than this size; 0 disables compression (default: 5 MiB)')
    args = parser.parse_args()
    if args.action == 'capture':
        result = capture(args.repo, args.run, args.log, args.destination,
            max_file_bytes=int(args.max_file_mib*MIB), max_total_bytes=int(args.max_total_mib*MIB),
            figures=args.figures, make_tar=args.tar)
    else:
        if args.gzip_over_mib < 0:
            parser.error('--gzip-over-mib cannot be negative')
        result = package(args.snapshot, args.destination, repo=args.repo, redact_literals=args.redact_literal,
                         gzip_over_bytes=int(args.gzip_over_mib*MIB))
    print(json.dumps(dict(destination=str(args.destination), files=len(result['files']),
                         errors=len(result['errors']), status=result['collection_status']), indent=2))


if __name__ == '__main__':
    main()
