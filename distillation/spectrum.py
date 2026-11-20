"""Generated-anchor spectrum study; never optimizes the student.

python -m distillation.spectrum run --config distillation/configs/spectrum.json
python -m distillation.spectrum analyze --output output/distillation/spectrum
"""
from __future__ import annotations
import argparse
import json
import subprocess
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from .config import Config, fingerprint, protocol, read_prompts, write_json


def eigensystem(g):
    flat = g.reshape(-1, g.shape[-1]).astype(np.float64)
    h = flat.T @ flat / len(flat)
    values, vectors = np.linalg.eigh(h)
    return h, np.maximum(values[::-1], 0), vectors[:, ::-1].copy()


def capture(g, basis, ranks=(64, 128), draws=2000, seed=329):
    """Prompt-cluster bootstrap; basis is fixed and fitted on OTHER prompts."""
    g = np.asarray(g, dtype=np.float64)
    total = np.square(g).sum(axis=(1, 2))
    if len(g) < 2 or total.sum() <= 0:
        raise ValueError('Need at least two held-out prompts with nonzero gradients')
    projections = g @ basis[:, :max(ranks)]
    energy = {k: np.square(projections[..., :k]).sum(axis=(1, 2)) for k in ranks}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(g), size=(draws, len(g)))
    denom = total[idx].sum(axis=1)
    # Zero-total bootstrap draws contain no gradient energy and are undefined.
    valid = denom > 0
    ratios = {k: energy[k][idx].sum(axis=1)[valid] / denom[valid] for k in ranks}
    result = {str(k): {'fraction': float(energy[k].sum() / total.sum()),
                      'ci95': np.quantile(ratios[k], [.025, .975]).tolist()} for k in ranks}
    delta = ratios[ranks[1]] - ratios[ranks[0]]
    result['extra_128_over_64'] = {
        'fraction': result[str(ranks[1])]['fraction'] - result[str(ranks[0])]['fraction'],
        'ci95': np.quantile(delta, [.025, .975]).tolist(),
    }
    return result


def analyze(root):
    root = Path(root)
    manifest = json.loads((root / 'study.json').read_text())
    chunks = []
    for path in sorted((root / 'chunks').glob('*/compact.pt')):
        bank = torch.load(path, map_location='cpu', weights_only=True)
        if bank['study_hash'] != manifest['study_hash']:
            raise ValueError(f'Conflicting study: {path}')
        chunks.append(bank)
    if not chunks:
        raise ValueError('No complete prompt batches available')
    ids = np.concatenate([np.array(b['prompt_ids']) for b in chunks])
    g = np.concatenate([b['gradients'].numpy() for b in chunks]).astype(np.float64)
    order = np.argsort(ids)
    ids, g = ids[order], g[order]
    if len(set(ids.tolist())) != len(ids) or not np.isfinite(g).all():
        raise ValueError('Duplicate prompts or non-finite gradients')
    # One held-out prompt per four in the deterministic shuffled prompt bank.
    heldout = ids % 4 == 0
    fit = ~heldout
    h_all, ev_all, _ = eigensystem(g)
    h_fit, ev_fit, u_fit = eigensystem(g[fit])
    numerical_rank = int((ev_fit > ev_fit[0] * 1e-10).sum())
    report = {
        'status': 'complete' if len(ids) == manifest['requested_prompts'] else 'partial',
        'coordinates': 'PickScore post-layernorm CLS before projection/normalization',
        'dimension': g.shape[-1], 'completed_prompts': len(ids),
        'requested_prompts': manifest['requested_prompts'],
        'samples_per_source_per_prompt': g.shape[1] // 2,
        'total_gradients': int(g.shape[0] * g.shape[1]),
        'fit_prompts': int(fit.sum()), 'heldout_prompts': int(heldout.sum()),
        'fit_numerical_rank': numerical_rank,
        'trace_H_all': float(np.trace(h_all)),
        'all_eigenvalues': ev_all.tolist(), 'fit_eigenvalues': ev_fit.tolist(),
        'all_anchor_energy': {str(k): float(ev_all[:k].sum() / ev_all.sum()) for k in (64, 128)},
        'fit_anchor_energy': {str(k): float(ev_fit[:k].sum() / ev_fit.sum()) for k in (64, 128)},
        'ci_scope': '95% percentile bootstrap of held-out prompts, conditional on the fixed fitted basis; does not include basis-fitting uncertainty.',
        'generation_settings': {k: manifest['pinned_protocol'][k] for k in
                                ('teacher_resolution', 'student_resolution', 'teacher_steps', 'student_steps')},
        'limitations': 'Spectrum depends on the chosen prompts and generation settings. Gradient energy is not preference accuracy. Original student is unadapted.',
        'study_hash': manifest['study_hash'],
    }
    if numerical_rank >= 128 and heldout.sum() >= 8:
        count = g.shape[1] // 2
        report['heldout'] = {
            'balanced': capture(g[heldout], u_fit),
            'teacher': capture(g[heldout, :count], u_fit),
            'original_student': capture(g[heldout, count:], u_fit),
        }
        # Diagnose whether held-out retention stabilizes as fit prompts increase.
        report['fit_size_sensitivity'] = []
        for n in (64, 128):
            if n < fit.sum():
                _, vals, basis = eigensystem(g[fit][:n])
                if (vals > vals[0] * 1e-10).sum() >= 128:
                    report['fit_size_sensitivity'].append({
                        'fit_prompts': n, 'heldout': capture(g[heldout], basis),
                    })
        report['comparison_valid'] = True
    else:
        report['comparison_valid'] = False
        report['reason'] = 'Insufficient fitted rank or held-out prompts for 64 versus 128.'
    torch.save({'gradients': torch.from_numpy(g), 'prompt_ids': ids.tolist(),
                'fit_prompt_ids': ids[fit].tolist(), 'heldout_prompt_ids': ids[heldout].tolist(),
                'H_all': torch.from_numpy(h_all), 'H_fit': torch.from_numpy(h_fit),
                'U_fit_128': torch.from_numpy(u_fit[:, :128].copy()),
                'eigenvalues_all': torch.from_numpy(ev_all.copy()),
                'eigenvalues_fit': torch.from_numpy(ev_fit.copy()),
                'study_hash': manifest['study_hash']}, root / 'spectrum.pt')
    write_json(root / 'spectrum-report.json', report)
    print('SPECTRUM_RESULT ' + json.dumps({k: v for k, v in report.items() if 'eigenvalues' not in k}), flush=True)
    return report


def run(cfg_path, minutes=45, chunk_size=32):
    cfg = Config.load(cfg_path)
    prompts = read_prompts(cfg.prompts)
    if cfg.teacher_samples != cfg.anchors_per_source:
        raise ValueError('Spectrum study requires equal teacher/student sample counts')
    root = Path(cfg.output).resolve()
    root.mkdir(parents=True, exist_ok=True)
    deadline = time.monotonic() + minutes * 60
    pinned = root / 'pinned-config.json'
    requested = protocol(cfg, prompts)
    if pinned.exists():
        saved = json.loads((root / 'study.json').read_text())
        if saved['requested_protocol'] != requested:
            raise ValueError('Requested study changed; use a fresh output directory')
        cfg = Config.load(pinned)
    else:
        from huggingface_hub import HfApi
        api = HfApi()
        for model_key, revision_key in [('teacher_model', 'teacher_revision'),
                                       ('student_model', 'student_revision'),
                                       ('pickscore_model', 'pickscore_revision'),
                                       ('pickscore_processor', 'processor_revision')]:
            setattr(cfg, revision_key, api.model_info(getattr(cfg, model_key), revision=getattr(cfg, revision_key)).sha)
        write_json(pinned, cfg.to_dict())
    fixed = protocol(cfg, prompts)
    study = {'requested_prompts': len(prompts), 'chunk_size': chunk_size,
             'requested_protocol': requested, 'pinned_protocol': fixed,
             'study_hash': fingerprint({'protocol': fixed, 'chunk_size': chunk_size}),
             'split': 'global prompt ID modulo 4 == 0 held out; all others fit'}
    existing = root / 'study.json'
    if existing.exists() and json.loads(existing.read_text()) != study:
        raise ValueError('Study manifest changed')
    write_json(existing, study)
    stop_reason = 'all_batches_complete'
    last_seconds = None
    for offset in range(0, len(prompts), chunk_size):
        batch = offset // chunk_size
        destination = root / 'chunks' / f'{batch:03d}'
        destination.mkdir(parents=True, exist_ok=True)
        if (destination / 'compact.pt').exists():
            continue
        remaining = deadline - time.monotonic()
        if remaining < 180 or (last_seconds is not None and remaining < 1.4 * last_seconds + 120):
            stop_reason = 'time_budget_before_next_batch'
            break
        subset = prompts[offset:offset + chunk_size]
        prompt_path = destination / 'prompts.jsonl'
        prompt_path.write_text(''.join(json.dumps({'prompt': p}) + '\n' for p in subset))
        batch_cfg = replace(cfg, prompts=str(prompt_path), output=str(destination),
                            rank=1, seed=cfg.seed + 1000 * batch)
        config_path = destination / 'config.json'
        write_json(config_path, batch_cfg.to_dict())
        started = time.monotonic()
        try:
            for stage in ('cache-teacher', 'cache-original', 'geometry'):
                subprocess.run([sys.executable, '-m', 'distillation.run', stage,
                                '--config', str(config_path)], check=True,
                               timeout=max(1, deadline - time.monotonic() - 120))
        except (subprocess.TimeoutExpired, subprocess.CalledProcessError) as exc:
            stop_reason = f'{type(exc).__name__}: {exc}'
            break
        bank = torch.load(destination / 'geometry.pt', map_location='cpu', weights_only=True)
        compact = {k: bank[k] for k in ('gradients', 'teacher_features', 'original_anchor_features',
                                       'teacher_scores', 'original_scores', 'protocol')}
        compact.update(prompt_ids=list(range(offset, offset + len(subset))), study_hash=study['study_hash'])
        temp = destination / 'compact.tmp'
        torch.save(compact, temp)
        temp.replace(destination / 'compact.pt')
        last_seconds = time.monotonic() - started
        with (root / 'timing.jsonl').open('a') as stream:
            stream.write(json.dumps({'batch': batch, 'seconds': last_seconds,
                                     'completed_prompts': offset + len(subset)}) + '\n')
        print(f'BATCH_COMPLETE {batch} prompts={offset + len(subset)}/{len(prompts)} seconds={last_seconds:.1f}', flush=True)
    write_json(root / 'run-status.json', {'stop_reason': stop_reason})
    return analyze(root)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=['run', 'analyze'])
    parser.add_argument('--config', default='distillation/configs/spectrum.json')
    parser.add_argument('--output', default='output/distillation/spectrum')
    parser.add_argument('--minutes', type=float, default=45)
    args = parser.parse_args()
    if args.stage == 'run':
        if not 0 < args.minutes <= 45:
            parser.error('Workload limit must be positive and at most 45 minutes')
        run(args.config, args.minutes)
    else:
        analyze(args.output)


if __name__ == '__main__':
    main()
