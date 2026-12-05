"""Run declared seeds sequentially, retaining failures and completed stages."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import time

from .run import save_json


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', default='configs/cloud_128d.json')
    parser.add_argument('--output', default='results/cloud_128d')
    parser.add_argument('--max-hours', type=float, default=23.5,
                        help='Campaign budget; leaves the VM running when the job ends.')
    args = parser.parse_args()
    if not 0 < args.max_hours < float('inf'):
        parser.error('--max-hours must be positive and finite')
    root = Path(args.output)
    root.mkdir(parents=True, exist_ok=True)
    protocol = json.loads(Path(args.config).read_text())
    started = time.monotonic()
    runs = []
    for seed in protocol['seeds']:
        remaining = args.max_hours * 3600 - (time.monotonic() - started)
        if runs and remaining < 1.25 * max(r['wall_seconds'] for r in runs) + 180:
            save_json(root / 'campaign.json', {'status': 'partial_time_budget', 'completed': runs,
                'next_seed': seed, 'note': 'Not enough time to start another seed conservatively.'})
            break
        save_json(root / 'campaign.json', {'status': 'running', 'active_seed': seed, 'completed': runs})
        result = subprocess.run([sys.executable, '-m', 'synthetic.highdim', '--seed', str(seed),
                                 '--config', args.config, '--output', str(root)])
        if result.returncode:
            save_json(root / 'campaign.json', {'status': 'stopped', 'failed_seed': seed,
                'exit_code': result.returncode, 'completed': runs, 'note': 'Inspect per-seed logs/readiness; no failed seed is discarded.'})
            return result.returncode
        summary = json.loads((root / f'seed{seed}/summary.json').read_text())
        runs.append({'seed': seed, 'wall_seconds': summary['wall_seconds'], 'peak_rss_mib': summary['peak_rss_mib']})
    else:
        save_json(root / 'campaign.json', {'status': 'complete', 'completed': runs,
                                         'wall_seconds': time.monotonic() - started})
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
