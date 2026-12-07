"""Single OT arm with shared reference generation and a matched report every 50 updates."""
import argparse
import fcntl
import json
from pathlib import Path
import sys
import time

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from cluster.public1k512 import atomic_json, command, read, require, sha


def configure(plan):
    plan['profile'] = '16-images-10-steps'
    plan['settings'] = dict(plan['settings'], student_steps=10, gradient_steps=2, lora_active_steps=2,
                            teacher_samples=16, student_batch=16, teacher_batch=16, geometry_anchor_total=32)
    plan['benchmark_updates'] = 0
    plan['benchmark_policy'] = 'First held-out result at update 50; one OT arm at preservation weight 0.01.'
    plan['adapter_schedule'] = 'LoRA active on denoising steps 9 and 10 for training and evaluation.'
    prep = plan['stages'][0]
    base = next(s for s in plan['stages'] if s['name'] == 'geometry')
    plan['stages'] = [prep]
    def add(name, parent, hours, stop=None):
        plan['stages'].append(dict(base, name=name, dependencies=[parent], walltime=f'{hours}:00:00', stop=stop))
    add('first-result', 'prepare-inputs', 24, 50)
    for name in ('reference-helper-1', 'reference-helper-2'):
        add(name, 'prepare-inputs', 16)
    parent = 'first-result'
    for step in (100, 150, 200, 250):
        name = f'checkpoint-result-{step}'
        add(name, parent, 24, step)
        parent = name
    plan['code_sha256']['cluster/public1k512_short.py'] = sha(Path(plan['repo']) / 'cluster/public1k512_short.py')
    return plan


def generate_anchors(inputs, wait):
    from distillation.comparisons import _compact_original_anchor_features, rows
    from distillation.config import Config, protocol
    from distillation.models import PickScoreFeatures, StudentSampler
    from distillation.numerics import strict_numerics

    cfg = Config.load(inputs / 'resolved-config.json')
    manifest = inputs / 'data/comparisons.jsonl'
    require(cfg.comparison_manifest_sha256 == sha(manifest), 'Prepared image manifest changed')
    comparisons = rows(manifest)
    counts = [cfg.geometry_anchor_total - len(r['images']) for r in comparisons]
    require(len(counts) == 1200 and set(counts) == {16}, 'Expected 1200 banks of 16 original anchors')
    spec = protocol(cfg, [r['prompt'] for r in comparisons if r['split'] == 'train'])
    require(spec == read(inputs / 'protocol.json'), 'Prepared reference protocol changed')
    work = inputs / 'geometry-anchors' / 'chunks'
    work.mkdir(parents=True, exist_ok=True)
    chunks = range(0, len(comparisons), 10)
    student = features = None
    with strict_numerics(cfg.strict_numerics):
        while True:
            for start in chunks:
                marker = work / f'{start:06d}.json'
                if marker.exists():
                    continue
                with (work / f'{start:06d}.lock').open('a') as lock:
                    try:
                        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    except BlockingIOError:
                        continue
                    if marker.exists():
                        continue
                    if student is None:
                        features = PickScoreFeatures(cfg)
                        student = StudentSampler(cfg, trainable=False)
                    indices = range(start, min(start + 10, len(comparisons)))
                    _compact_original_anchor_features(cfg, comparisons, features, spec, counts,
                                                      prompt_indices=indices, student=student)
                    atomic_json(marker, dict(start=start, prompts=len(indices), images=sum(counts[i] for i in indices)))
            if not wait or all((work / f'{i:06d}.json').exists() for i in chunks):
                return
            time.sleep(10)


def perform(plan, stage):
    paths = plan['paths']
    inputs = Path(paths['inputs'])
    run = paths['runs']['ot-pres1e-2']
    evaluation = paths['evaluations']['ot-pres1e-2']
    name = stage['name']
    if name == 'prepare-inputs':
        for key, value in plan['source_identity'].items():
            require(sha(Path(paths['source']) / key) == value, 'Frozen Pick-a-Pic source changed')
        command(plan, ['-m', 'distillation.prepare_resolution', '--source', paths['source'], '--output',
                       str(inputs), '--short-schedule'])
        return
    cfg = read(inputs / 'resolved-config.json')
    require(all(cfg.get(k) == v for k, v in plan['settings'].items()), 'Generation settings changed')
    receipt = read(inputs / 'resolution-preparation.json')
    require(receipt['teacher_count_histogram'] == {'train': {'16': 1000}, 'heldout': {'16': 200}},
            'Expected sixteen cached SDXL images per training and development prompt')
    if name.startswith('reference-helper') or name == 'first-result':
        args = ['cluster/public1k512_short.py', '--inputs', str(inputs)]
        command(plan, args + (['--wait-for-all'] if name == 'first-result' else []))
        if name.startswith('reference-helper'):
            return
        command(plan, ['-m', 'distillation.experiment', *receipt['geometry_arguments']])
        if not (Path(run) / 'training-variant.json').is_file():
            command(plan, ['cluster/fork_training.py', 'create', '--source', str(inputs), '--output', run,
                           '--preservation-weight', '0.01', '--learning-rate', '1e-5', '--updates', '250',
                           '--accumulation-steps', '4', '--gradient-steps', '2', '--link-inputs'])
    step = stage['stop']
    command(plan, ['cluster/fork_training.py', 'run', run, '--stop-after-updates', str(step)])
    command(plan, ['-m', 'distillation.evaluate_checkpoints', '--source', str(inputs), '--run', run,
                   '--output', evaluation, '--every', '50', '--through-step', str(step), '--retry-incomplete'])
    result = read(Path(evaluation) / 'trajectory.json')['evaluations'][-1]
    require(result['step'] == step, 'Missing held-out checkpoint report')
    print('CHECKPOINT_RESULT', step, json.dumps(result['metrics']), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--inputs', type=Path, required=True)
    parser.add_argument('--wait-for-all', action='store_true')
    args = parser.parse_args()
    generate_anchors(args.inputs, args.wait_for_all)
