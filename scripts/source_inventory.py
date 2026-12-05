"""Verify or restore original research sources from this branch's inventory."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[1]


def digest(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest()


def relative_path(value: str) -> Path:
    path = Path(value)
    if path.is_absolute() or '..' in path.parts:
        raise ValueError(f'Invalid inventory path: {value}')
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    commands.add_parser('verify')
    restore = commands.add_parser('restore')
    restore.add_argument('--prefix', required=True, help='Original workspace-relative source prefix')
    restore.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    inventory = json.loads((ROOT/'reproducibility/source_manifest.json').read_text())
    records = inventory['files']
    if args.command == 'restore':
        prefix = str(relative_path(args.prefix)).rstrip('/')
        records = [r for r in records if r['source'] == prefix or r['source'].startswith(prefix+'/')]
        if not records:
            parser.error(f'No source records match {args.prefix!r}')
    cache: dict[tuple[str | None, str], bytes] = {}
    verified = restored = excluded = 0
    failures = []
    for row in records:
        if 'path' not in row:
            excluded += 1
            continue
        try:
            path = relative_path(row['path'])
            ref = row.get('git_ref')
            original_path = relative_path(row.get('git_path', row['path'])) if ref else path
            key = (ref, str(original_path))
            if key not in cache:
                cache[key] = (subprocess.check_output(['git', 'show', f'{ref}:{original_path.as_posix()}'], cwd=ROOT)
                              if ref else (ROOT/path).read_bytes())
            content = cache[key]
            if digest(content) != row['sha256']:
                raise ValueError('Original source SHA-256 mismatch')
            if 'published_sha256' in row:
                if digest((ROOT/path).read_bytes()) != row['published_sha256']:
                    raise ValueError('Published source SHA-256 mismatch')
            verified += 1
            if args.command == 'restore':
                target = args.output/relative_path(row['source'])
                # Reject symlink escapes as well as parent traversal.
                target.resolve().relative_to(args.output.resolve())
                if target.exists() and target.read_bytes() != content:
                    raise ValueError(f'Refusing to overwrite {target}')
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(content)
                restored += 1
        except (OSError, ValueError, subprocess.CalledProcessError) as exc:
            failures.append({'source': row['source'], 'error': str(exc)})
    print(json.dumps(dict(verified=verified, restored=restored, excluded_merge_files=excluded,
                          unique_sources=len(cache), failures=failures), indent=2))
    if failures:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
