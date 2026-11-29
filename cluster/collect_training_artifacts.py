#!/usr/bin/env python3
"""Inventory and download existing cluster artifacts; never modify the cluster.

Run from a local terminal so SSH can ask for authentication. Requires
ssh, rsync and local Python 3.9+; remote python3 uses only the standard library.
The default destination, output/, is ignored by Git. No uploads or deletions
are performed. Existing local files may be refreshed from the remote originals.
Manifest/config references to images outside these run directories are preserved
as text, not downloaded. Collection completeness covers selected artifacts only.
"""
import argparse
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path, PurePosixPath
import re
import shlex
import shutil
import subprocess
import sys
import tempfile


EXPECTED_ARTIFACTS = (
    'summary.md', 'summary.json', 'metrics.png', 'metrics.pdf',
    'geometry-report.json', 'geometry.pt', 'comparison-features.pt',
    'train.jsonl', 'training.csv', 'evaluation.jsonl', 'evaluation-report.json',
    'resolved-config.json', 'environment.json', 'status.json', 'stages.jsonl',
    'data', 'preview', 'latest-checkpoint.txt',
)


def validate_run_name(name):
    if not isinstance(name, str) or not re.fullmatch(r'generated-[A-Za-z0-9][A-Za-z0-9._-]*', name) or '..' in name:
        raise ValueError('Run names must be generated-* directory names without slashes or traversal')
    return name


def validate_relative(path):
    if (not isinstance(path, str) or not path or path.startswith('/')
            or any(c in path for c in '\x00\r\n\\')
            or any(part in ('', '.', '..') for part in path.split('/'))):
        raise ValueError(f'Unsafe inventory path: {path!r}')
    return path


def validate_remote_root(path):
    if not isinstance(path, str) or not path.startswith('/') or path == '/':
        raise ValueError('Remote roots must be absolute directories, not /')
    validate_relative(path[1:].rstrip('/'))
    return path.rstrip('/')


def select_checkpoints(names, latest, run_root, mode):
    """Prefer the saved pointer when safe, otherwise the largest numeric step."""
    names = sorted((name for name in names if re.fullmatch(r'checkpoint-\d+', name)),
                   key=lambda name: (int(name.split('-')[1]), name))
    warnings = []
    if mode == 'all':
        return names, warnings
    if latest:
        candidate = PurePosixPath(latest.strip())
        if not candidate.is_absolute():
            candidate = PurePosixPath(run_root) / candidate
        if candidate.parent == PurePosixPath(run_root) and candidate.name in names:
            return [candidate.name], warnings
        warnings.append('latest-checkpoint.txt did not name a safe existing checkpoint; used highest numeric checkpoint')
    return names[-1:], warnings


# These functions are also sent verbatim to remote Python. They perform only
# stat/list/read operations; no mkdir, writes, downloads, or model loading.
def remote_inventory(output_root, logs_root, requested_runs, mode):
    result = dict(schema_version=1, output_root=output_root, logs_root=logs_root,
                  checkpoint_mode=mode, runs=[], entries=[], warnings=[], errors=[])

    def walk(directory, prefix, source):
        try:
            children = sorted(os.scandir(directory), key=lambda item: item.name)
        except OSError as error:
            result['errors'].append(f'Cannot list {directory}: {error}')
            return
        for child in children:
            relative = prefix + '/' + child.name if prefix else child.name
            try:
                validate_relative(relative)
                info = child.stat(follow_symlinks=False)
                if child.is_symlink():
                    result['entries'].append(dict(source=source, path=relative, kind='symlink',
                                                  target=os.readlink(child.path), copied=False))
                    result['warnings'].append(f'Symlink not followed or downloaded: {source}/{relative}')
                elif child.is_dir(follow_symlinks=False):
                    walk(child.path, relative, source)
                elif child.is_file(follow_symlinks=False):
                    if not os.access(child.path, os.R_OK):
                        raise OSError('File is not readable')
                    result['entries'].append(dict(source=source, path=relative, kind='file',
                                                  bytes=info.st_size, mtime_ns=info.st_mtime_ns))
                else:
                    result['errors'].append(f'Unsupported nonregular artifact: {source}/{relative}')
            except (OSError, ValueError) as error:
                result['errors'].append(f'Cannot inventory {source}/{relative}: {error}')

    if os.path.islink(output_root) or not os.path.isdir(output_root):
        raise ValueError('Remote output root must be a real directory, not a symlink')
    available = {item.name: item for item in os.scandir(output_root) if item.name.startswith('generated-')}
    names = requested_runs or sorted(available)
    if not names:
        result['errors'].append('No generated-* run directories found')
    for name in names:
        validate_run_name(name)
        run_root = output_root + '/' + name
        item = available.get(name)
        if item is None or item.is_symlink() or not item.is_dir(follow_symlinks=False):
            result['errors'].append(f'Run missing, unreadable, or a symlink: {name}')
            if item is not None and item.is_symlink():
                result['entries'].append(dict(source='output', path=name, kind='symlink',
                                              target=os.readlink(run_root), copied=False))
            continue
        try:
            children = sorted(os.scandir(run_root), key=lambda child: child.name)
            checkpoints = [child.name for child in children if re.fullmatch(r'checkpoint-\d+', child.name)
                           and child.is_dir(follow_symlinks=False)]
            latest = None
            pointer = run_root + '/latest-checkpoint.txt'
            if os.path.isfile(pointer) and not os.path.islink(pointer):
                with open(pointer) as stream:
                    latest = stream.read(16385)
                if len(latest) > 16384:
                    raise ValueError('Oversized latest-checkpoint.txt')
            selected, warnings = select_checkpoints(checkpoints, latest, run_root, mode)
            result['warnings'].extend(name + ': ' + warning for warning in warnings)
            missing = [artifact for artifact in EXPECTED_ARTIFACTS if not os.path.exists(run_root + '/' + artifact)]
            if not selected:
                missing.append('checkpoint-*')
            result['runs'].append(dict(name=name, selected_checkpoints=selected,
                                       omitted_checkpoints=[c for c in checkpoints if c not in selected],
                                       latest_checkpoint_text=latest, missing_artifacts=missing))
            # Walk each selected top-level child, preserving every other artifact.
            for child in children:
                if re.fullmatch(r'checkpoint-\d+', child.name) and child.name not in selected and not child.is_symlink():
                    continue
                relative = name + '/' + child.name
                validate_relative(relative)
                if child.is_dir(follow_symlinks=False) and not child.is_symlink():
                    walk(child.path, relative, 'output')
                elif child.is_symlink():
                    result['entries'].append(dict(source='output', path=relative, kind='symlink',
                                                  target=os.readlink(child.path), copied=False))
                    result['warnings'].append(f'Symlink not followed or downloaded: output/{relative}')
                elif child.is_file(follow_symlinks=False):
                    info = child.stat(follow_symlinks=False)
                    if not os.access(child.path, os.R_OK):
                        raise OSError(f'Unreadable file: {child.path}')
                    result['entries'].append(dict(source='output', path=relative, kind='file',
                                                  bytes=info.st_size, mtime_ns=info.st_mtime_ns))
                else:
                    result['errors'].append(f'Unsupported artifact: {relative}')
        except (OSError, ValueError) as error:
            result['errors'].append(f'Cannot inventory run {name}: {error}')
    if logs_root and os.path.isdir(logs_root) and not os.path.islink(logs_root) and os.access(logs_root, os.R_OK | os.X_OK):
        try:
            for item in sorted(os.scandir(logs_root), key=lambda child: child.name):
                if not item.name.startswith('pickscore-') or not item.name.endswith(('.out', '.err', '.log')):
                    continue
                validate_relative(item.name)
                if item.is_symlink():
                    result['entries'].append(dict(source='logs', path=item.name, kind='symlink',
                                                  target=os.readlink(item.path), copied=False))
                    result['warnings'].append(f'Log symlink not downloaded: {item.name}')
                elif item.is_file(follow_symlinks=False) and os.access(item.path, os.R_OK):
                    info = item.stat(follow_symlinks=False)
                    result['entries'].append(dict(source='logs', path=item.name, kind='file',
                                                  bytes=info.st_size, mtime_ns=info.st_mtime_ns))
                else:
                    result['warnings'].append(f'Log unavailable: {item.name}')
        except OSError as error:
            result['warnings'].append(f'Optional logs unavailable: {error}')
    elif logs_root:
        result['warnings'].append(f'Optional log directory unavailable: {logs_root}')
    return result


def remote_program():
    import inspect
    functions = (validate_run_name, validate_relative, select_checkpoints, remote_inventory)
    return ('import json, os, re, sys\nfrom pathlib import PurePosixPath\n'
            + 'EXPECTED_ARTIFACTS = ' + repr(EXPECTED_ARTIFACTS) + '\n'
            + '\n'.join(inspect.getsource(function) for function in functions)
            + '\nargs = json.loads(sys.argv[1])\nprint(json.dumps(remote_inventory(**args)))\n')


def ensure_local_path(root, relative):
    validate_relative(relative)
    root = Path(root)
    for part in (root, *root.parents):
        if part.is_symlink():
            raise ValueError(f'Local destination has a symlink ancestor: {part}')
    current = root
    for component in relative.split('/'):
        current = current / component
        if current.is_symlink():
            raise ValueError(f'Refusing to write through a local symlink: {current}')
    return current


def disk_requirement(entries):
    sizes = [entry['bytes'] for entry in entries if entry['kind'] == 'file']
    if any(type(value) is not int or value < 0 for value in sizes):
        raise ValueError('Invalid file sizes in remote inventory')
    # Reserve all selected bytes even if some files already exist, plus room for
    # a large temporary file and a small metadata/filesystem margin.
    return math.ceil(sum(sizes) * 1.05) + max(sizes, default=0) + 64 * 1024**2


def require_space(entries, free):
    needed = disk_requirement(entries)
    if needed > free:
        raise OSError(f'Insufficient local disk space: need {needed:,} bytes conservatively; {free:,} free')
    return needed


def save_inventory(path, inventory):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(inventory, indent=2) + '\n')
    temporary.replace(path)


def collect(args):
    if not re.fullmatch(r'[A-Za-z0-9._-]+@[A-Za-z0-9.-]+', args.remote):
        raise ValueError('--remote must be a user@hostname, without SSH options')
    output_root = validate_remote_root(args.remote_root)
    logs_root = validate_remote_root(args.remote_logs or str(PurePosixPath(output_root).parent / 'logs'))
    requested = [validate_run_name(name) for name in args.run]
    if len(set(requested)) != len(requested):
        raise ValueError('Duplicate --run arguments')
    local = Path(os.path.abspath(args.local_output))
    ensure_local_path(local, '.collection')
    payload = dict(output_root=output_root, logs_root=logs_root, requested_runs=requested, mode=args.checkpoint_mode)
    command = 'python3 -c ' + shlex.quote(remote_program()) + ' ' + shlex.quote(json.dumps(payload))
    print(f'Inventorying {args.remote}:{output_root}; authenticate in this terminal if requested.', flush=True)
    response = subprocess.run(['ssh', args.remote, command], stdout=subprocess.PIPE, text=True, check=True)
    try:
        inventory = json.loads(response.stdout)
    except json.JSONDecodeError as error:
        raise ValueError('Remote inventory did not return JSON; check remote Python and SSH login output') from error
    if inventory.get('schema_version') != 1 or inventory.get('output_root') != output_root or inventory.get('logs_root') != logs_root:
        raise ValueError('Unexpected remote inventory identity')
    entries = inventory['entries']
    seen = set()
    for entry in entries:
        validate_relative(entry['path'])
        if entry['source'] not in ('output', 'logs') or entry['kind'] not in ('file', 'symlink'):
            raise ValueError('Unsupported remote inventory entry')
        if entry['source'] == 'output':
            validate_run_name(entry['path'].split('/')[0])
        key = (entry['source'], entry['path'])
        if key in seen:
            raise ValueError('Duplicate remote inventory path')
        seen.add(key)
        if entry['kind'] == 'file':
            relative = entry['path'] if entry['source'] == 'output' else 'cluster-logs/' + entry['path']
            ensure_local_path(local, relative)
    needed = disk_requirement(entries)
    local.mkdir(parents=True, exist_ok=True)
    metadata_root = local / '.collection'
    metadata_root.mkdir(exist_ok=True)
    session = Path(tempfile.mkdtemp(prefix=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ-'), dir=metadata_root))
    manifest_path = session / 'inventory.json'
    inventory.update(remote=args.remote, local_output=str(local), created_utc=datetime.now(timezone.utc).isoformat(),
                     local_metadata=str(session), status='inventory_only' if args.inventory_only else 'inventoried',
                     selected_regular_bytes=sum(e['bytes'] for e in entries if e['kind'] == 'file'),
                     conservative_required_bytes=needed, local_free_bytes=shutil.disk_usage(local).free,
                     collection_scope='Selected regular files under generated-* run directories and readable matching cluster logs.',
                     external_references='Manifest/config paths are preserved verbatim. Referenced files outside selected run directories are not downloaded or validated.',
                     verification='Local regular-file type and inventoried size; remote content hashes are not computed.')
    save_inventory(manifest_path, inventory)
    print(f'Inventory: {manifest_path}\nSelected files: {sum(e["kind"] == "file" for e in entries)}, '
          f'{inventory["selected_regular_bytes"]:,} bytes; checkpoints={args.checkpoint_mode}', flush=True)
    print('External images referenced by manifests/configs are not included; pointers are preserved verbatim.', flush=True)
    unresolved = bool(inventory['errors'] or any(run['missing_artifacts'] for run in inventory['runs'])
                      or any(e['kind'] == 'symlink' for e in entries))
    if args.inventory_only:
        if unresolved:
            print('Inventory is partial: missing artifacts, errors, or skipped symlinks are recorded.', file=sys.stderr)
        return 1 if unresolved else 0
    try:
        require_space(entries, inventory['local_free_bytes'])
        inventory['status'] = 'transferring'
        save_inventory(manifest_path, inventory)
        for source, remote_root in [('output', output_root), ('logs', logs_root)]:
            selected = [e for e in entries if e['source'] == source and e['kind'] == 'file']
            if not selected:
                continue
            listing = session / (source + '-files.txt')
            listing.write_text(''.join(e['path'] + '\n' for e in selected))
            destination = local if source == 'output' else local / 'cluster-logs'
            destination.mkdir(exist_ok=True)
            # These flags work with macOS's older rsync too. No --delete, -L,
            # --inplace, --protect-args, or GNU-only progress switches.
            subprocess.run(['rsync', '-rt', '--safe-links', '--progress', '--stats', '--files-from=' + str(listing),
                            '-e', 'ssh', args.remote + ':' + shlex.quote(remote_root + '/'),
                            str(destination) + '/'], check=True)
        failures = []
        for entry in entries:
            if entry['kind'] != 'file':
                continue
            relative = entry['path'] if entry['source'] == 'output' else 'cluster-logs/' + entry['path']
            path = ensure_local_path(local, relative)
            if not path.is_file() or path.stat().st_size != entry['bytes']:
                failures.append(relative)
        inventory['local_verification_failures'] = failures
        inventory['status'] = 'partial' if unresolved or failures else 'collected'
        save_inventory(manifest_path, inventory)
        if inventory['status'] == 'partial':
            print('Partial collection; inspect missing_artifacts, errors, symlinks and verification failures in inventory.json.', file=sys.stderr)
            return 1
        print(f'Collected and size-checked selected artifacts in {local}.', flush=True)
        return 0
    except (OSError, subprocess.CalledProcessError, ValueError) as error:
        inventory.update(status='partial', transfer_error=str(error))
        save_inventory(manifest_path, inventory)
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    remote = os.environ.get('PICK_REMOTE')
    remote_root = os.environ.get('PICK_REMOTE_ROOT')
    parser.add_argument('--remote', default=remote, required=not remote,
                        help='SSH user@host; required unless PICK_REMOTE is set; terminal authentication is supported')
    parser.add_argument('--remote-root', default=remote_root, required=not remote_root,
                        help='Absolute remote output directory; required unless PICK_REMOTE_ROOT is set')
    parser.add_argument('--remote-logs', help='Optional log root; default is the output parent/logs; readable pickscore-*.out/.err/.log files only')
    parser.add_argument('--local-output', type=Path, default=Path(__file__).resolve().parents[1] / 'output',
                        help='Local destination (default: repository output/, ignored by Git)')
    parser.add_argument('--run', action='append', default=[], metavar='generated-NAME', help='Collect only this run; repeat to select several; default all generated-* runs')
    parser.add_argument('--checkpoint-mode', choices=('final', 'all'), default='final',
                        help='final: safe latest pointer or highest numeric checkpoint; all: every checkpoint')
    parser.add_argument('--inventory-only', action='store_true', help='Save inventory without rsync; exit1 if requested artifacts are missing/unresolved')
    try:
        return collect(parser.parse_args())
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        print(f'Collection failed: {error}', file=sys.stderr)
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
