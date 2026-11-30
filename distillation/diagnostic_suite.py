"""Write a controlled GPU experiment plan; execute only with --execute."""
import argparse
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
import time


def plan(source, output, updates=100, profile='full'):
    if profile not in ('full', 'pilot'):
        raise ValueError('Unknown diagnostic profile')
    commands = []
    initialization = output / 'selective-s2-p0' / 'initialization.pt'
    for samples in (2, 4):
        for weight in (0, .001, .01):
            name = f'selective-s{samples}-p{weight:g}'
            commands.append((name, ['--mode', 'selective', '--student-samples', str(samples),
                                   '--preservation-weight', str(weight)]))
    for mode in (('reward',) if profile == 'pilot' else ('reward', 'global', 'mixture', 'euclidean')):
        commands.append((mode, ['--mode', mode, '--student-samples', '4', '--preservation-weight', '0']))
    for precision in (() if profile == 'pilot' else ('fp32', 'bf16', 'fp16')):
        for checkpointing in ('on', 'off'):
            name = f'numerics-{precision}-{checkpointing}'
            commands.append((name, ['--mode', 'selective', '--student-samples', '4', '--preservation-weight', '0',
                                   '--precision', precision, '--checkpointing', checkpointing,
                                   '--numerics', '--updates', '1']))
    if profile == 'pilot':
        # Measure the derivative path before spending time on optimizer controls.
        # The first case still supplies the exact initialization to every case.
        commands[0][1].append('--numerics')
        # Put the positive control next so a short run can distinguish an OT
        # problem from a broken sampler/reward path.
        commands.insert(1, commands.pop())
    return [[sys.executable, '-m', 'distillation.controlled_diagnostic', '--source', str(source),
             '--output', str(output / name), '--updates', str(updates), '--save-final-adapter', *options,
             *(['--prompts', '2', '--evaluate-every', str(updates), '--gradient-every', str(updates)]
               if profile == 'pilot' else []),
             *(['--initialization', str(initialization)] if i else [])]
            for i, (name, options) in enumerate(commands)]


def execute(commands, output, max_seconds):
    """Bound total execution, including descendant processes; retain partial logs."""
    if not math.isfinite(max_seconds) or max_seconds <= 0:
        raise ValueError('Execution requires a positive finite deadline')
    output = Path(output)
    started = time.monotonic()
    report = dict(status='running', max_seconds=max_seconds, cases=[],
                  diagnostic_only=True, planned_cases=len(commands))

    def save():
        report['seconds'] = time.monotonic() - started
        temporary = output / 'suite-report.tmp'
        temporary.write_text(json.dumps(report, indent=2) + '\n')
        temporary.replace(output / 'suite-report.json')

    save()
    for i, command in enumerate(commands):
        remaining = max_seconds - (time.monotonic() - started)
        if remaining <= 0:
            report['status'] = 'deadline_reached'
            break
        case = dict(command=command, status='running')
        report['cases'].append(case)
        save()
        with (output / f'case-{i:02d}.log').open('w') as log:
            process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            try:
                code = process.wait(timeout=remaining)
            except BaseException as error:
                os.killpg(process.pid, signal.SIGTERM)
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    os.killpg(process.pid, signal.SIGKILL)
                    process.wait()
                case['status'] = report['status'] = ('deadline_reached' if isinstance(error, subprocess.TimeoutExpired)
                                                   else 'interrupted')
                save()
                if not isinstance(error, subprocess.TimeoutExpired):
                    raise
                break
        case.update(status='complete' if code == 0 else 'failed', exit_code=code)
        save()
        if code:
            report['status'] = 'failed'
            break
    else:
        report['status'] = 'complete'
    save()
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--updates', type=int, default=100)
    parser.add_argument('--profile', choices=('full', 'pilot'), default='full')
    parser.add_argument('--max-seconds', type=float, help='Required with --execute; total wall-clock deadline')
    parser.add_argument('--execute', action='store_true')
    args = parser.parse_args()
    if not 1 <= args.updates <= 200:
        parser.error('--updates must be in [1,200]')
    if args.execute and (args.max_seconds is None or not math.isfinite(args.max_seconds) or args.max_seconds <= 0):
        parser.error('--execute requires a finite positive --max-seconds')
    commands = plan(args.source.resolve(), args.output.resolve(), args.updates, args.profile)
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / 'plan.json').write_text(json.dumps(commands, indent=2) + '\n')
    print(json.dumps(commands, indent=2))
    if args.execute:
        report = execute(commands, args.output, args.max_seconds)
        if report['status'] != 'complete':
            raise SystemExit(124 if report['status'] == 'deadline_reached' else 1)


if __name__ == '__main__':
    main()
