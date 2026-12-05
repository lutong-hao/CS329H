"""Retain immutable rollback checkpoints alongside an already-running sweep."""
import argparse
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import time

import torch


class Archive:
    def __init__(self, sweep, every=500):
        self.sweep = Path(sweep)
        self.root = self.sweep / 'checkpoint-archive'
        self.root.mkdir(exist_ok=True)
        self.every = every
        self.index_path = self.root / 'index.json'
        self.index = json.loads(self.index_path.read_text()) if self.index_path.exists() else {}

    def capture(self, name, *, force=False):
        source = self.sweep / 'trials' / name / 'last.pt'
        if not source.exists():
            return
        row = self.index.setdefault(name, dict(snapshots={}))
        stat = source.stat()
        signature = [stat.st_ino, stat.st_size, stat.st_mtime_ns]
        if row.get('last_seen') == signature and not force:
            return
        folder = self.root / name
        folder.mkdir(exist_ok=True)
        capture = folder / f'.capture-{os.getpid()}.pt'
        capture.unlink(missing_ok=True)
        # Training atomically replaces last.pt. Linking pins one complete inode,
        # even if the next training save happens during inspection or hashing.
        os.link(source, capture)
        try:
            pinned = capture.stat()
            signature = [pinned.st_ino, pinned.st_size, pinned.st_mtime_ns]
            state = torch.load(capture, map_location='cpu', weights_only=True, mmap=True)
            assert all(k in state for k in ('head', 'optimizer', 'rng', 'step', 'config'))
            step, config = state['step'], state['config']
            steps_epoch = math.ceil(config['train_pairs'] / config['batch_size'])
            keep = force or not row['snapshots'] or step % self.every == 0 or step % steps_epoch == 0
            del state
            if keep:
                target = folder / f'step-{step:06d}.pt'
                if not target.exists():
                    os.link(capture, target)
                if str(step) not in row['snapshots']:
                    digest = hashlib.sha256()
                    with target.open('rb') as handle:
                        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b''):
                            digest.update(chunk)
                    row['snapshots'][str(step)] = dict(path=str(target), step=step,
                        epoch=step / steps_epoch, bytes=target.stat().st_size,
                        sha256=digest.hexdigest(), full_resume_state=True,
                        captured_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()))
                    print(json.dumps(dict(trial=name, **row['snapshots'][str(step)])), flush=True)
            row['last_seen'] = signature
            temporary = self.index_path.with_suffix('.tmp')
            temporary.write_text(json.dumps(self.index, indent=2) + '\n')
            temporary.replace(self.index_path)
        finally:
            capture.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--sweep', type=Path, required=True)
    parser.add_argument('--every', type=int, default=500)
    parser.add_argument('--once', action='store_true')
    args = parser.parse_args()
    assert args.every > 0 and args.every % 50 == 0
    torch.set_num_threads(1)
    archive = Archive(args.sweep, args.every)
    with (archive.root / '.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        trials = json.loads((args.sweep / 'sweep.json').read_text())['trials']
        seen_running = False
        while True:
            progress = json.loads((args.sweep / 'supervisor-progress.json').read_text())
            running = bool(progress['active'] or progress['pending'])
            done = seen_running and not running
            seen_running |= running
            expired = time.time() > float((args.sweep / 'deadline').read_text()) + 120
            for trial in trials:
                archive.capture(trial['name'], force=args.once or done or expired)
            if args.once or done or expired:
                return
            time.sleep(10)


if __name__ == '__main__':
    main()
