#!/usr/bin/env python3
"""Print compact status for numerical probes, fixed-training diagnostics, and DPO."""
import argparse
import json
from pathlib import Path


def read(path):
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        print(f'Not readable yet: {path}')
        return None


def finite_difference_summary(check):
    """Keep derivative evidence without tensors or model-stage gradient logs."""
    if not isinstance(check, dict):
        return None
    keys = ('status', 'component', 'direction', 'prefix_policy', 'unperturbed_loss',
            'repeated_unperturbed_loss', 'repeated_loss_abs_difference', 'caveat')
    result = {key: check[key] for key in keys if key in check}
    row_keys = ('epsilon', 'plus_loss', 'minus_loss', 'analytic_directional_derivative',
                'central_difference', 'absolute_error', 'relative_error',
                'central_loss_signal_abs', 'signal_to_repeat_span')
    records = check.get('records')
    if isinstance(records, list):
        result['records'] = [{key: row[key] for key in row_keys if key in row}
                             for row in records if isinstance(row, dict)]
    return result


def comparison_summary(comparison):
    if not isinstance(comparison, dict):
        return None
    result = {key: comparison[key] for key in
              ('reference', 'compared', 'checkpointing', 'tracing_enabled_on_both', 'features')
              if key in comparison}
    gradients = comparison.get('gradients')
    if isinstance(gradients, dict):
        # These are scalar norm/angle comparisons, not parameter gradient arrays.
        keys = ('status', 'max_abs', 'relative_l2', 'reference_l2', 'compared_l2', 'cosine')
        result['gradients'] = {
            name: {key: values[key] for key in keys if key in values}
            for name, values in gradients.items() if isinstance(values, dict)
        }
    return result


def inspect_probe(path):
    report_path = path if path.suffix == '.json' else path / 'report.json'
    report = read(report_path)
    if not isinstance(report, dict):
        print(json.dumps({'probe': str(path), 'status': 'not available'}, indent=2))
        return
    result = {'probe': str(path), 'status': report.get('status', 'not recorded'),
              'derivative_validation': report.get('derivative_validation', 'not recorded (legacy or incomplete report)')}
    if report.get('error'):
        result['error'] = report['error']
    print(json.dumps(result, indent=2))
    records = report.get('records', [])
    for row in records if isinstance(records, list) else []:
        if not isinstance(row, dict):
            continue
        result = {key: row[key] for key in
                  ('phase', 'prompt_id', 'replay_features', 'frozen_prefix_features', 'frozen_prefix_losses')
                  if key in row}
        for key in ('checkpointing_comparison', 'repeated_vjp_comparison'):
            if key in row:
                result[key] = comparison_summary(row[key])
        if isinstance(row.get('trace_comparisons'), dict):
            result['trace_comparisons'] = {
                setting: comparison_summary(value)
                for setting, value in row['trace_comparisons'].items()
            }
        for key in ('feature_loss_checks', 'fixed_cotangent_checks'):
            check = row.get(key)
            if not isinstance(check, dict):
                continue
            result[key] = {field: check[field] for field in
                           ('feature_shape', 'feature_dtype', 'interpretation') if field in check}
            if isinstance(check.get('components'), dict):
                result[key]['components'] = {
                    name: finite_difference_summary(value)
                    for name, value in check['components'].items()
                }
        if 'finite_difference' in row:
            result['finite_difference'] = finite_difference_summary(row['finite_difference'])
        print(json.dumps(result, indent=2))


def latest_training_record(path):
    """Find the latest complete JSON object while a running job appends a row."""
    if not path.is_file():
        return None, 'Training log not available yet.'
    latest, unreadable = None, 0
    try:
        with path.open() as stream:
            for line in stream:
                if not line.strip():
                    continue
                try:
                    value = json.loads(line)
                except ValueError:
                    unreadable += 1
                    continue
                if isinstance(value, dict):
                    latest = value
    except OSError:
        return None, 'Training log is not readable yet.'
    note = f'Skipped {unreadable} incomplete or invalid training-log row(s).' if unreadable else None
    return latest, note


def inspect_controlled(root):
    names = ('selective-pres1e-2', 'selective-pres0', 'reward-pres0', 'selective-pres1e-3')
    reports, plans, hashes = {}, {}, {}
    for name in names:
        report = read(root / name / 'report.json')
        result = {'run': name, 'status': report.get('status', 'not recorded')
                  if isinstance(report, dict) else 'not available'}
        if isinstance(report, dict):
            reports[name] = report
            if isinstance(report.get('plan'), (dict, list)):
                plans[name] = report['plan']
            adapter_hash = report.get('initial_adapter_sha256')
            if isinstance(adapter_hash, str) and adapter_hash:
                hashes[name] = adapter_hash
            configuration = report.get('configuration')
            policy = report.get('numerics_policy')
            result.update(updates=report.get('optimizer_updates'),
                          precision=configuration.get('precision') if isinstance(configuration, dict) else None,
                          numerics_policy_enabled=policy.get('enabled') if isinstance(policy, dict) else None,
                          initial_adapter_sha256=hashes.get(name),
                          clipping_fraction=report.get('clipping_fraction'), error=report.get('error'))
            evaluations = report.get('evaluations')
            evaluations = [row for row in evaluations if isinstance(row, dict)] if isinstance(evaluations, list) else []
            if evaluations:
                result['fixed_cases_initial'] = evaluations[0].get('mean')
                result['fixed_cases_latest'] = evaluations[-1].get('mean')
                result['latest_evaluated_step'] = evaluations[-1].get('step')
            probes = report.get('gradient_probes')
            probes = [row for row in probes if isinstance(row, dict)] if isinstance(probes, list) else []
            if probes:
                keys = ('step', 'scope', 'components', 'pairwise_alignment', 'negative_reward_gradient_norm',
                        'objective_negative_reward_cosine', 'interpretation')
                result['latest_gradient_probe'] = {key: probes[-1][key] for key in keys if key in probes[-1]}
        latest, note = latest_training_record(root / name / 'train.jsonl')
        if latest is not None:
            keys = ('step', 'grad_norm', 'parameter_update', 'same_batch_changes', 'frozen_prefix_update')
            result['latest_training_update'] = {key: latest[key] for key in keys if key in latest}
        if note:
            result['training_log_note'] = note
        print(json.dumps(result, indent=2))

    def agreement(values):
        entries = list(values.values())
        return all(value == entries[0] for value in entries[1:]) if len(entries) >= 2 else None

    comparison = dict(
        reports_available=list(reports), reports_missing=[name for name in names if name not in reports],
        fixed_prompt_noise_plan=dict(same_among_available=agreement(plans), available=list(plans),
            missing_from_available_reports=[name for name in reports if name not in plans]),
        initial_adapter_hash=dict(same_among_available=agreement(hashes), available=hashes,
            missing_from_available_reports=[name for name in reports if name not in hashes]),
        interpretation='Prompt/noise plan equality and initial adapter byte equality are separate checks. '
                       'Missing adapter hashes leave initialization unverified. A null agreement means fewer than two values are available. '
                       'same_batch_changes resamples the full trajectory; frozen_prefix_update holds the pre-update prefix fixed.')
    print(json.dumps({'controlled_comparison': comparison}, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--controlled', type=Path)
    parser.add_argument('--dpo', type=Path)
    parser.add_argument('--probe', type=Path, action='append', default=[],
                        help='Probe directory or report.json; may be repeated')
    args = parser.parse_args()
    if args.controlled is None and args.dpo is None and not args.probe:
        parser.error('Provide --controlled, --dpo, and/or --probe')
    for path in args.probe:
        inspect_probe(path)
    if args.controlled:
        inspect_controlled(args.controlled)
    if args.dpo:
        print('DPO training:', json.dumps(read(args.dpo / 'status.json')))
        evaluation = args.dpo / 'matched-evaluation'
        print('Matched evaluation:', json.dumps(read(evaluation / 'status.json')))
        report = read(evaluation / 'evaluation-report.json')
        if report:
            print(json.dumps({key: report['metrics'][key] for key in
                              ('pickscore_gain', 'pickscore_win_fraction', 'preservation_squared')}, indent=2))
        comparison = read(evaluation / 'matched-comparison.json')
        if comparison:
            print(json.dumps(comparison, indent=2))


if __name__ == '__main__':
    main()
