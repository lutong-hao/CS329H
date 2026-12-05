#!/usr/bin/env python3
"""Summarize a sanitized handoff bundle without changing its original evidence.

Reads only manifest-listed files and verifies their published SHA256 hashes.
Gzipped JSON/JSONL is supported. Matplotlib is imported only when making plots.
All outputs go into a fresh directory, normally BUNDLE/overview/.
"""
from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import math
from pathlib import Path, PurePosixPath
import statistics


def sha(data):
    return hashlib.sha256(data).hexdigest()


def finite(value):
    return type(value) in (int, float) and math.isfinite(value)


class Bundle:
    def __init__(self, root):
        self.root = Path(root).resolve()
        self.manifest_bytes = (self.root / 'manifest.json').read_bytes()
        self.manifest = json.loads(self.manifest_bytes)
        self.files = {}
        self.used = {}
        self.cache = {}
        for row in self.manifest['files']:
            path = row['path']
            parts = PurePosixPath(path).parts
            if not parts or path.startswith('/') or any(part in ('.', '..') for part in parts) or '\\' in path:
                raise ValueError('Unsafe manifest path')
            if path in self.files:
                raise ValueError('Duplicate manifest path: ' + path)
            self.files[path] = row

    def find(self, path):
        if path in self.files:
            return path
        return path + '.gz' if path + '.gz' in self.files else None

    def text(self, path):
        if path not in self.cache:
            current = self.root
            for part in PurePosixPath(path).parts:
                current = current / part
                if current.is_symlink():
                    raise ValueError('Artifact symlink is not allowed: ' + path)
            data = current.read_bytes()
            record = self.files[path]
            if sha(data) != record['public_sha256'] or len(data) != record['public_bytes']:
                raise ValueError('Artifact public hash/size mismatch: ' + path)
            self.used[path] = record['public_sha256']
            if path.endswith('.gz'):
                data = gzip.decompress(data)
                if ('redacted_uncompressed_sha256' in record and
                        sha(data) != record['redacted_uncompressed_sha256']):
                    raise ValueError('Uncompressed artifact hash mismatch: ' + path)
            self.cache[path] = data.decode('utf-8')
        return self.cache[path]

    def object(self, path, default=None):
        found = self.find(path)
        return json.loads(self.text(found)) if found else default


def training_rows(text, *, log_fallback=False):
    rows = []
    for line in text.splitlines():
        if not line.strip():
            continue
        if log_fallback:
            start = line.find('{')
            if start < 0:
                continue
            line = line[start:]
        try:
            row = json.loads(line)
        except ValueError:
            if log_fallback:
                continue
            raise ValueError('Invalid JSONL in a published training trace')
        if (isinstance(row, dict) and type(row.get('step')) is int and row['step'] > 0
                and finite(row.get('loss')) and 'attempt' not in row):
            rows.append(row)
    steps = [row['step'] for row in rows]
    if len(set(steps)) != len(steps) or steps != sorted(steps):
        raise ValueError('Training trace contains duplicate or out-of-order successful steps')
    return rows


def evaluation_step(report):
    name = PurePosixPath(report.get('checkpoint', '')).name
    if name.startswith('checkpoint-') and name[len('checkpoint-'):].isdigit():
        return int(name[len('checkpoint-'):])
    return None


def summarize(bundle):
    traces, run_data, evaluations = {}, [], []
    roots = set()
    for path in bundle.files:
        plain = path[:-3] if path.endswith('.gz') else path
        if plain.endswith('/train.jsonl') or plain.endswith('/train.log'):
            roots.add(str(PurePosixPath(plain).parent))
    # Associate evaluations using the recorded checkpoint's parent run, rather
    # than guessing from benchmark/checkpoints output-directory suffixes.
    for path in bundle.files:
        plain = path[:-3] if path.endswith('.gz') else path
        if not plain.endswith('/evaluation-report.json'):
            continue
        report = json.loads(bundle.text(path))
        if report.get('artifact_kind') == 'derived' and 'report' in report:
            report = report['report']
        run_name = PurePosixPath(report.get('checkpoint', '')).parent.name
        status_path = str(PurePosixPath(plain).parent / 'status.json')
        status = bundle.object(status_path, {})
        evaluations.append(dict(run=run_name, checkpoint_step=evaluation_step(report),
            status=status.get('status', 'unverified'), path=path,
            heldout_prompts=report.get('heldout_prompts'), samples_per_prompt=report.get('samples_per_prompt'),
            metrics=report.get('metrics', {}), limitations=report.get('limitations')))
    for root in sorted(roots):
        trace_path = bundle.find(root + '/train.jsonl')
        fallback = trace_path is None
        if fallback:
            trace_path = bundle.find(root + '/train.log')
        rows = training_rows(bundle.text(trace_path), log_fallback=fallback)
        if not rows:
            continue
        config = bundle.object(root + '/train-config.json') or bundle.object(root + '/resolved-config.json', {})
        status = bundle.object(root + '/status.json', {})
        execution = bundle.object(root + '/train-execution.json', {})
        name = PurePosixPath(root).name
        is_dpo = bundle.find(root + '/dpo-config.json') is not None or '-dpo-' in name
        method = 'Diffusion DPO' if is_dpo else 'Selective OT'
        weight = None if is_dpo else config.get('preservation_weight')
        label = method if is_dpo else f'Selective OT λ={weight:g}' if finite(weight) else method
        target = config.get('updates')
        last_step = rows[-1]['step']
        recorded_status = status.get('status', bundle.manifest.get('run_statuses', {}).get(root, 'unavailable'))
        if type(target) is int and last_step >= target:
            progress = 'configured updates recorded'
        elif recorded_status == 'benchmark_complete':
            progress = 'benchmark only; full training incomplete'
        else:
            progress = 'partial training trace'
        threshold = config.get('max_grad_norm')
        if not finite(threshold) or threshold <= 0:
            threshold = None
        norms = [row['grad_norm'] for row in rows if finite(row.get('grad_norm'))]
        clipping = dict(threshold=threshold, observed_updates=len(norms),
            exceed_count=sum(value > threshold for value in norms) if threshold is not None else None,
            exceed_fraction=sum(value > threshold for value in norms)/len(norms) if threshold is not None and norms else None,
            median_pre_clipping_norm=statistics.median(norms) if norms else None,
            minimum_pre_clipping_norm=min(norms) if norms else None,
            maximum_pre_clipping_norm=max(norms) if norms else None,
            interpretation='Observed total gradient norm before clipping. Exceedance does not by itself establish optimization failure.')
        matched = sorted([item for item in evaluations if item['run'] == name],
                         key=lambda item: (-1 if item['checkpoint_step'] is None else item['checkpoint_step'], item['path']))
        completed = [item for item in matched if item['status'] == 'complete']
        final = next((item for item in reversed(completed)
                      if type(target) is int and target > 0 and item['checkpoint_step'] == target), None)
        item = dict(run=root, method=method, label=label, preservation_weight=weight,
            source_status=recorded_status, training_progress=progress, configured_updates=target,
            recorded_updates=len(rows), first_step=rows[0]['step'], last_step=last_step,
            missing_step_labels=last_step-len(rows), execution_stop_step=execution.get('execution_stop_step'),
            learning_rate=config.get('learning_rate'), clipping=clipping,
            training_trace=trace_path, trace_source='stdout log fallback' if fallback else 'train.jsonl',
            last_training_record=rows[-1], evaluations=matched,
            latest_completed_evaluation=completed[-1] if completed else None,
            final_evaluation_status='complete' if final else 'pending or not present in this snapshot',
            final_evaluation=final)
        run_data.append(item)
        traces[root] = rows
    return dict(schema_version=1, captured_utc=bundle.manifest.get('captured_utc'),
        collection_status=bundle.manifest.get('collection_status'), runs=run_data,
        limitations=[
            'Snapshot evidence only: source status may be stale after a scheduler stop; this is not a live job-status query.',
            'Partial runs and missing final evaluations must not be reported as completed comparisons.',
            'OT and DPO optimize different objectives; their scalar losses are not comparable across methods.',
            'Training rows use changing prompts/noise. Curves are not fixed-batch optimization tests.',
            'PickScore is an automatic reward; these are development evaluations, conditional on one trained adapter.']), traces


def metric(entry, name, field='mean'):
    return entry.get('metrics', {}).get(name, {}).get(field) if entry else None


def write_csv(path, rows, columns):
    with path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def plots(summary, traces, output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    count = len(summary['runs'])
    if not count:
        return
    fig, axes = plt.subplots(count, 2, figsize=(12, max(3.3*count, 4)), squeeze=False, constrained_layout=True)
    for index, run in enumerate(summary['runs']):
        rows = traces[run['run']]
        steps = [row['step'] for row in rows]
        loss_axis, norm_axis = axes[index]
        names = ['loss'] if run['method'] == 'Diffusion DPO' else ['loss', 'transport', 'weighted_preservation']
        for name in names:
            values = [(row['preservation'] * run['preservation_weight']
                       if finite(run['preservation_weight']) and finite(row.get('preservation')) else math.nan) if name == 'weighted_preservation'
                      else row.get(name, math.nan) for row in rows]
            if any(finite(value) for value in values):
                loss_axis.plot(steps, values, label=name.replace('_', ' '), linewidth=1)
        loss_axis.set_ylabel('Within-run scalar objective')
        loss_axis.set_title(f"{run['label']} — {run['last_step']}/{run['configured_updates']} updates\n{run['training_progress']}")
        loss_axis.legend(fontsize=8)
        norms = [row.get('grad_norm', math.nan) for row in rows]
        norm_axis.plot(steps, norms, linewidth=1, label='pre-clipping norm')
        threshold = run['clipping']['threshold']
        if threshold is not None:
            norm_axis.axhline(threshold, color='red', linestyle='--', linewidth=1, label=f'clip threshold {threshold:g}')
        norm_axis.set_yscale('symlog', linthresh=1)
        norm_axis.set_ylim(bottom=0)  # Gradient norms are nonnegative; keep zero visible.
        fraction, median = run['clipping']['exceed_fraction'], run['clipping']['median_pre_clipping_norm']
        description = f'{fraction:.1%} above threshold; median {median:.3g}' if fraction is not None and median is not None else 'clipping statistics incomplete'
        norm_axis.set_title(description)
        norm_axis.set_ylabel('Total gradient norm (symlog)')
        norm_axis.legend(fontsize=8)
        for axis in (loss_axis, norm_axis):
            axis.set_xlabel('Successful optimizer update')
            axis.grid(alpha=.2)
    fig.suptitle('Training snapshot: separate objective scales for each method\nOT and DPO loss values are not cross-method quality comparisons', fontsize=12)
    for extension in ('png', 'pdf'):
        fig.savefig(output / ('training-curves.' + extension), dpi=160)
    plt.close(fig)


def generate(bundle_path, output, *, make_plots=True):
    bundle = Bundle(bundle_path)
    summary, traces = summarize(bundle)
    if not summary['runs']:
        raise ValueError('No successful training rows are available in the selected bundle')
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    (output / 'summary.json').write_text(json.dumps(summary, indent=2, allow_nan=False)+'\n')
    rows = []
    for run in summary['runs']:
        final = run['final_evaluation']
        rows.append(dict(run=run['run'], method=run['method'], preservation_weight=run['preservation_weight'],
            recorded_updates=run['recorded_updates'], last_step=run['last_step'], configured_updates=run['configured_updates'],
            training_progress=run['training_progress'], source_status=run['source_status'],
            clipping_threshold=run['clipping']['threshold'], clipped_fraction=run['clipping']['exceed_fraction'],
            median_pre_clipping_norm=run['clipping']['median_pre_clipping_norm'],
            final_evaluation_status=run['final_evaluation_status'],
            final_pickscore_gain=metric(final, 'pickscore_gain'),
            final_pickscore_gain_ci95=json.dumps(metric(final, 'pickscore_gain', 'ci95')) if final else '',
            final_pickscore_win_fraction=metric(final, 'pickscore_win_fraction'),
            final_preservation_squared=metric(final, 'preservation_squared')))
    write_csv(output / 'summary.csv', rows, list(rows[0]))
    evaluation_rows = []
    for run in summary['runs']:
        for entry in run['evaluations']:
            evaluation_rows.append(dict(run=run['run'], checkpoint_step=entry['checkpoint_step'], status=entry['status'],
                heldout_prompts=entry['heldout_prompts'], samples_per_prompt=entry['samples_per_prompt'],
                pickscore_gain=metric(entry, 'pickscore_gain'),
                pickscore_gain_ci95=json.dumps(metric(entry, 'pickscore_gain', 'ci95')),
                pickscore_win_fraction=metric(entry, 'pickscore_win_fraction'),
                preservation_squared=metric(entry, 'preservation_squared'), path=entry['path']))
    write_csv(output / 'evaluations.csv', evaluation_rows, ['run', 'checkpoint_step', 'status', 'heldout_prompts',
        'samples_per_prompt', 'pickscore_gain', 'pickscore_gain_ci95', 'pickscore_win_fraction', 'preservation_squared', 'path'])
    if make_plots:
        plots(summary, traces, output)
    lines = ['# Training snapshot overview', '',
        'These files are derived from the sanitized bundle; original artifacts are unchanged. '
        'OT and DPO scalar losses use separate objectives and must not be compared as quality scores.', '',
        '| Method | Training updates | Clipped | Median norm | Final evaluation |', '|---|---:|---:|---:|---|']
    for run in summary['runs']:
        fraction, median = run['clipping']['exceed_fraction'], run['clipping']['median_pre_clipping_norm']
        lines.append(f"| {run['label']} | {run['last_step']}/{run['configured_updates']} ({run['training_progress']}) | "
            f"{f'{fraction:.1%}' if fraction is not None else 'unavailable'} | "
            f"{f'{median:.3g}' if median is not None else 'unavailable'} | {run['final_evaluation_status']} |")
    lines += ['', '`summary.csv` contains final-step evaluation values only when present and complete. '
        '`evaluations.csv` lists every available evaluation separately with its checkpoint step and status. '
        'A completed benchmark evaluation is not a completed final evaluation.', '',
        'Clipping frequency alone does not diagnose optimization failure. The paired fixed-batch clipping diagnostic '
        'measures actual parameter updates and losses before/after them.', '']
    if make_plots:
        lines += ['![Training curves](training-curves.png)', '']
    (output / 'README.md').write_text('\n'.join(lines))
    derived = dict(schema_version=1, kind='derived_overview',
        source_manifest_sha256=sha(bundle.manifest_bytes), inputs=bundle.used,
        generator=dict(path='scripts/summarize_public_training.py', sha256=sha(Path(__file__).read_bytes())),
        files={path.name: dict(sha256=sha(path.read_bytes()), bytes=path.stat().st_size)
               for path in sorted(output.iterdir()) if path.is_file()})
    (output / 'derived-manifest.json').write_text(json.dumps(derived, indent=2)+'\n')
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bundle', type=Path, required=True)
    parser.add_argument('--output', type=Path, help='Fresh output directory; default BUNDLE/overview')
    parser.add_argument('--no-plots', action='store_true', help='Generate JSON/CSV/Markdown using stdlib only')
    args = parser.parse_args()
    output = args.output or args.bundle / 'overview'
    summary = generate(args.bundle, output, make_plots=not args.no_plots)
    print(json.dumps(dict(output=str(output), runs=len(summary['runs'])), indent=2))


if __name__ == '__main__':
    main()
