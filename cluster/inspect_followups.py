#!/usr/bin/env python3
"""Print compact status for fixed-training diagnostics and a matched DPO run."""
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--controlled', type=Path)
    parser.add_argument('--dpo', type=Path)
    args = parser.parse_args()
    if args.controlled is None and args.dpo is None:
        parser.error('Provide --controlled and/or --dpo')
    if args.controlled:
        plans = []
        for name in ('selective-pres1e-2', 'selective-pres0', 'reward-pres0'):
            report = read(args.controlled / name / 'report.json')
            result = {'run': name, 'status': report.get('status') if report else 'not available'}
            if report:
                plans.append(report['plan'])
                result.update(updates=report['optimizer_updates'], clipping_fraction=report.get('clipping_fraction'),
                              error=report.get('error'))
                evaluations = report.get('evaluations', [])
                if evaluations:
                    result['fixed_cases_initial'] = evaluations[0]['mean']
                    result['fixed_cases_latest'] = evaluations[-1]['mean']
                    result['latest_evaluated_step'] = evaluations[-1]['step']
                if report.get('gradient_probes'):
                    result['latest_gradient_probe'] = report['gradient_probes'][-1]
            print(json.dumps(result, indent=2))
        if len(plans) > 1:
            print('Same fixed prompt/noise plan across available reports:', all(p == plans[0] for p in plans))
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
