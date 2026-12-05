"""Benchmark actual cached-feature updates under concurrent CPU workers."""
import argparse
import json
import os
from pathlib import Path
import resource
import statistics
import subprocess
import sys
import time


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--root', type=Path, default=Path('/opt/siglip-attention'))
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--workers', type=int, default=4)
    p.add_argument('--threads', type=int, default=1)
    p.add_argument('--microbatch', type=int, default=16)
    p.add_argument('--steps', type=int, default=4)
    p.add_argument('--epochs', type=int, default=4)
    p.add_argument('--worker', type=int)
    p.add_argument('--sweep', type=Path)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    if a.worker is None:
        children = []
        for i in range(a.workers):
            log = (a.out / f'worker-{i}.log').open('w')
            cmd = [sys.executable, __file__, '--root', str(a.root), '--out', str(a.out),
                   '--threads', str(a.threads), '--microbatch', str(a.microbatch),
                   '--steps', str(a.steps), '--worker', str(i)]
            if a.sweep:
                cmd += ['--sweep', str(a.sweep)]
            env = dict(os.environ, OMP_NUM_THREADS=str(a.threads), MKL_NUM_THREADS=str(a.threads),
                       OPENBLAS_NUM_THREADS='1', PYTHONDONTWRITEBYTECODE='1')
            children.append((subprocess.Popen(cmd, stdout=log, stderr=log, env=env), log))
        codes = [child.wait() for child, _ in children]
        for _, log in children: log.close()
        assert codes == [0] * a.workers, codes
        runs = [json.loads((a.out / f'worker-{i}.json').read_text()) for i in range(a.workers)]
        median = statistics.mean(statistics.median(r['seconds'][1:]) for r in runs)
        report = dict(workers=a.workers, threads=a.threads, microbatch=a.microbatch,
            mean_steady_update_seconds=median, aggregate_pairs_per_second=a.workers * 128 / median,
            epochs=a.epochs,
            estimated_four_trials_hours_with_15pct_overhead=469 * a.epochs * median * ((4 + a.workers - 1) // a.workers) * 1.15 / 3600,
            sum_worker_peak_rss_mib=sum(r['peak_rss_mib'] for r in runs), runs=runs)
        if a.sweep:
            config = json.loads((a.sweep / 'sweep.json').read_text())
            report['estimated_parallel_training_hours_with_15pct_overhead'] = ((config['train_pairs'] + 127) // 128) * config['epochs'] * median * 1.15 / 3600
        (a.out / 'report.json').write_text(json.dumps(report, indent=2) + '\n')
        print(json.dumps(report), flush=True)
        return
    import torch
    import torch.nn.functional as F
    from common import dataset
    from frozen_sweep_common import FrozenCache, make_head, pair_logits, MANIFEST
    torch.set_num_threads(a.threads)
    torch.set_num_interop_threads(1)
    config = json.loads((a.sweep / 'sweep.json').read_text()) if a.sweep else {}
    count = config.get('train_pairs', 60000)
    splits, sha = dataset(Path(config.get('data_path', a.root / 'large-attention-v1/data')), (count, 6000, 2000))
    assert sha == config.get('manifest', MANIFEST)
    cache = FrozenCache(a.root, config.get('expansion_cache'))
    head = make_head().train()
    opt = torch.optim.AdamW(head.parameters(), lr=1e-4)
    order = torch.randperm(count, generator=torch.Generator().manual_seed(329))
    times = []
    for step in range(a.steps):
        start = time.monotonic()
        opt.zero_grad(set_to_none=True)
        ix = order[step * 128:(step + 1) * 128]
        loss_sum = 0.
        for micro in ix.split(a.microbatch):
            z, y = pair_logits(head, cache, [splits['train'][i] for i in micro.tolist()])
            loss = F.binary_cross_entropy_with_logits(z, y)
            (loss * len(micro) / len(ix)).backward()
            loss_sum += float(loss.detach()) * len(micro) / len(ix)
        grad = float(torch.nn.utils.clip_grad_norm_(head.parameters(), 1., error_if_nonfinite=True))
        opt.step()
        times.append(time.monotonic() - start)
        print(json.dumps(dict(step=step, seconds=times[-1], loss=loss_sum, grad=grad)), flush=True)
    result = dict(parameters=sum(p.numel() for p in head.parameters()), seconds=times,
                  peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024)
    (a.out / f'worker-{a.worker}.json').write_text(json.dumps(result, indent=2) + '\n')


if __name__ == '__main__':
    main()
