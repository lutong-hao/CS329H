"""Write a controlled GPU experiment plan; execute only with --execute."""
import argparse
import json
from pathlib import Path
import subprocess
import sys


def plan(source, output, updates=100):
    commands = []
    initialization = output / 'selective-s2-p0' / 'initialization.pt'
    for samples in (2, 4):
        for weight in (0, .001, .01):
            name = f'selective-s{samples}-p{weight:g}'
            commands.append((name, ['--mode', 'selective', '--student-samples', str(samples),
                                   '--preservation-weight', str(weight)]))
    for mode in ('reward', 'global', 'mixture', 'euclidean'):
        commands.append((mode, ['--mode', mode, '--student-samples', '4', '--preservation-weight', '0']))
    for precision in ('fp32', 'bf16', 'fp16'):
        for checkpointing in ('on', 'off'):
            name = f'numerics-{precision}-{checkpointing}'
            commands.append((name, ['--mode', 'selective', '--student-samples', '4', '--preservation-weight', '0',
                                   '--precision', precision, '--checkpointing', checkpointing,
                                   '--numerics', '--updates', '1']))
    return [[sys.executable, '-m', 'distillation.controlled_diagnostic', '--source', str(source),
             '--output', str(output / name), '--updates', str(updates), '--save-final-adapter', *options,
             *(['--initialization', str(initialization)] if i else [])]
            for i, (name, options) in enumerate(commands)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--updates', type=int, default=100)
    parser.add_argument('--execute', action='store_true')
    args = parser.parse_args()
    if not 1 <= args.updates <= 200:
        parser.error('--updates must be in [1,200]')
    commands = plan(args.source.resolve(), args.output.resolve(), args.updates)
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / 'plan.json').write_text(json.dumps(commands, indent=2) + '\n')
    print(json.dumps(commands, indent=2))
    if args.execute:
        for command in commands:
            subprocess.run(command, check=True)


if __name__ == '__main__':
    main()
