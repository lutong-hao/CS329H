"""Fresh 512px campaign planning, durable Slurm submission, and guarded stages.

Submission/inspection use only the standard library. GPU science remains in
the existing experiment, training, and matched-evaluation entry points.
"""
from __future__ import annotations

import argparse
import datetime
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import re
import statistics
import subprocess
import sys
import time

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

ARMS = ('ot-pres1e-2', 'ot-pres5e-3', 'dpo')
WEIGHTS = {'ot-pres1e-2': .01, 'ot-pres5e-3': .005}
EXPECTED = dict(student_resolution=512, student_steps=20, gradient_steps=4, lora_active_steps=4,
    student_guidance=7.5, precision='fp32', strict_numerics=True, save_original_anchor_pngs=True,
    teacher_image_policy='student_resolution', teacher_source='cached_comparisons',
    variable_teacher_samples=True, ot_sample_policy='match_teacher', geometry_anchors='balanced_fill',
    geometry_anchor_total=64, teacher_samples=32, min_teacher_samples=2, student_batch=32, teacher_batch=32,
    rank=64, lora_rank=8, seed=329, updates=250, accumulation_steps=4,
    checkpoint_every=50, learning_rate=1e-5, max_grad_norm=1., prompt_sampling='shuffled_epochs')
EVAL_STEPS = tuple(range(EXPECTED['checkpoint_every'], EXPECTED['updates'] + 1, EXPECTED['checkpoint_every']))


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read(path):
    return json.loads(Path(path).read_text())


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.tmp')
    with temporary.open('w') as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write('\n')
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def utc():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def wall_seconds(value):
    match = re.fullmatch(r'(?:(\d+)-)?(\d+):(\d{2}):(\d{2})', value)
    require(match is not None, 'Walltimes must use HH:MM:SS or D-HH:MM:SS')
    days, hours, minutes, seconds = [int(v or 0) for v in match.groups()]
    require(minutes < 60 and seconds < 60 and (not days or hours < 24), 'Invalid walltime')
    total = ((days * 24 + hours) * 60 + minutes) * 60 + seconds
    require(total > 0, 'Walltime must be positive')
    return total


def setting(env, name, default=None):
    value = env.get(name, default)
    require(bool(value), 'Set ' + name + ' explicitly')
    return value


def build_plan(env=None, repo=REPO):
    env = os.environ if env is None else env
    repo = Path(repo).resolve()
    project = Path(env.get('PICK_PROJECT_ROOT', str(repo))).expanduser().resolve()
    account, partition = setting(env, 'PICK_ACCOUNT'), setting(env, 'PICK_PARTITION')
    output_root = Path(env.get('PICK_OUTPUT_ROOT', str(project / 'output'))).expanduser().resolve()
    source = Path(env.get('PICK_512_SOURCE', str(output_root / 'public5k64-inputs-256-min14-fp32'))).expanduser().resolve()
    root = Path(env.get('PICK_512_ROOT', str(output_root / 'public1k512-20step-ot-last4'))).expanduser().resolve()
    require(source.is_dir(), 'PICK_512_SOURCE must be an existing frozen 256px input directory')
    require(not (root.is_relative_to(source) or source.is_relative_to(root)), 'Fresh campaign and 256px source must not overlap')
    require(root != repo and not repo.is_relative_to(root), 'Campaign must not contain the repository')
    source_cfg, request = read(source / 'resolved-config.json'), read(source / 'request.json')
    require(source_cfg['student_resolution'] == 256, 'Source must be the existing 256px input bank')
    require(request['train_pairs'] >= 1000 and request['eval_pairs'] >= 200,
            'The cached source pool must contain at least 1000 training and 200 development prompts')
    require(not (source / 'initial-training-state.pt').exists(), 'Select the frozen input bank, not a trained adapter run')
    times = dict(prepare=env.get('PICK_512_PREPARE_TIME', '04:00:00'),
        geometry=env.get('PICK_512_GEOMETRY_TIME', '3-00:00:00'),
        benchmark=env.get('PICK_512_BENCHMARK_TIME', '12:00:00'),
        ot=env.get('PICK_512_OT_TIME', '7-00:00:00'),
        dpo=env.get('PICK_512_DPO_TIME', '24:00:00'),
        evaluation=env.get('PICK_512_EVAL_TIME', '12:00:00'),
        gate=env.get('PICK_512_GATE_TIME', '02:00:00'))
    for value in times.values():
        wall_seconds(value)
    train_gpu = env.get('PICK_512_TRAIN_GPU', 'h200nvl')
    dpo_gpu = env.get('PICK_512_DPO_GPU', train_gpu)
    eval_gpu = env.get('PICK_512_EVAL_GPU', 'a6000')
    eval_node = env.get('PICK_512_EVAL_NODE', '')
    for value in (train_gpu, dpo_gpu, eval_gpu):
        require(re.fullmatch(r'[A-Za-z0-9_-]+', value) is not None, 'GPU type must be a single Slurm GRES type')
    require(not eval_node or re.fullmatch(r'[A-Za-z0-9_.-]+', eval_node) is not None, 'Evaluation node must be one node name')
    paths = dict(root=str(root), source=str(source), inputs=str(root / 'inputs'),
        runs={arm: str(root / 'runs' / arm) for arm in ARMS},
        evaluations={arm: str(root / 'evaluations' / arm) for arm in ARMS},
        comparison=str(root / 'comparison'), timings=str(root / 'timings'))
    stages = []

    def stage(name, dependencies, walltime, gpu=None, arm=None, node=None, *, start=None, stop=None):
        stages.append(dict(name=name, dependencies=dependencies, walltime=walltime,
            gpu=gpu, arm=arm, node=node, cpus=8 if gpu else 4,
            memory='96G' if gpu else '32G', start=start, stop=stop))

    stage('prepare-inputs', [], times['prepare'])
    stage('geometry', ['prepare-inputs'], times['geometry'], train_gpu)
    stage('prepare-arms', ['geometry'], times['prepare'])
    for arm in ARMS:
        stage('benchmark-' + arm, ['prepare-arms'], times['benchmark'], dpo_gpu if arm == 'dpo' else train_gpu, arm)
    stage('benchmark-gate', ['benchmark-' + arm for arm in ARMS], times['gate'])
    for arm in ARMS:
        previous_train, previous_eval, start = 'benchmark-gate', None, 10
        for stop in EVAL_STEPS:
            suffix = arm if stop == EVAL_STEPS[-1] else f'{arm}-{stop}'
            train_name, eval_name = 'train-' + suffix, 'evaluate-' + suffix
            stage(train_name, [previous_train], times['dpo' if arm == 'dpo' else 'ot'],
                  dpo_gpu if arm == 'dpo' else train_gpu, arm, start=start, stop=stop)
            dependencies = [train_name] + ([previous_eval] if previous_eval else [])
            stage(eval_name, dependencies, times['evaluation'], eval_gpu, arm, eval_node or None, stop=stop)
            previous_train, previous_eval, start = train_name, eval_name, stop
    stage('compare', ['evaluate-' + arm for arm in ARMS], times['gate'])
    code = sorted((repo / 'distillation').glob('*.py')) + [repo / 'cluster' / name for name in
        ('public1k512.py', 'public1k512.sbatch', 'public1k512.sh', 'env.sh', 'fork_training.py', 'time_command.py')]
    from distillation.prepare_resolution import TARGET_PRESET
    code.append(repo / 'distillation/configs' / TARGET_PRESET.name)
    plan = dict(schema_version=1, repo=str(repo), project=str(project), output_root=str(output_root),
        account=account, partition=partition,
        python=str(Path(env.get('PICK_VENV', str(project / '.venv'))).expanduser().resolve() / 'bin/python'),
        hf_home=str(Path(env.get('PICK_HF_HOME', str(project / 'cache/huggingface'))).expanduser().resolve()),
        paths=paths, settings=EXPECTED, benchmark_updates=10, final_updates=250,
        source_identity={name: sha(source / name) for name in ('resolved-config.json', 'request.json')},
        code_sha256={str(p.relative_to(repo)): sha(p) for p in code}, stages=stages,
        benchmark_policy='Finite/memory/state/timing checks only; no reward-quality selection and no benchmark evaluation.',
        adapter_schedule='OT uses LoRA only at denoising steps 17 through 20. DPO uses LoRA at all 20 evaluation steps.')
    if env.get('PICK_512_PROFILE') == '16-images-10-steps':
        from cluster.public1k512_short import configure
        return configure(plan)
    return plan


def campaign_path(plan):
    return Path(plan['paths']['root']) / 'campaign.json'


def load_campaign(path):
    plan = read(path)
    require(Path(path).resolve() == campaign_path(plan), 'Campaign path does not match its frozen plan')
    require(plan.get('schema_version') == 1, 'Unsupported campaign schema')
    for name, value in plan['code_sha256'].items():
        require(sha(Path(plan['repo']) / name) == value, 'Campaign code changed; do not mix code versions: ' + name)
    return plan


def sbatch_command(plan, stage, ids):
    root = Path(plan['paths']['root'])
    command = ['sbatch', '--parsable', '--account=' + plan['account'], '--partition=' + plan['partition'],
        '--nodes=1', '--ntasks=1', '--cpus-per-task=' + str(stage['cpus']), '--mem=' + stage['memory'],
        '--time=' + stage['walltime'], '--no-requeue', '--kill-on-invalid-dep=yes',
        '--job-name=p1k512-' + stage['name'], '--chdir=' + plan['repo'], '--export=ALL',
        '--output=' + str(root / 'logs' / (stage['name'] + '-%j.out'))]
    if stage['gpu']:
        command.append('--gres=gpu:' + stage['gpu'] + ':1')
    if stage.get('node'):
        command.append('--nodelist=' + stage['node'])
    if stage['dependencies']:
        command.append('--dependency=afterok:' + ':'.join(ids[key] for key in stage['dependencies']))
    return command + [str(Path(plan['repo']) / 'cluster/public1k512.sbatch'), str(campaign_path(plan)), stage['name']]


def submit(plan, runner=subprocess.run, *, inputs_only=False):
    root = Path(plan['paths']['root'])
    if root.exists():
        require(campaign_path(plan).is_file(), 'Existing campaign directory is not owned by this launcher; choose a fresh path')
    else:
        root.mkdir(parents=True, exist_ok=False)
        atomic_json(campaign_path(plan), plan)
    with (root / '.submission.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        require(read(campaign_path(plan)) == plan, 'Campaign settings/code differ from saved plan; existing jobs will not be changed')
        path = root / 'submission.json'
        receipt = read(path) if path.exists() else dict(plan_sha256=fingerprint(plan), jobs={}, pending=None)
        require(receipt['plan_sha256'] == fingerprint(plan), 'Submission receipt plan mismatch')
        require(not receipt.get('pending'), 'A previous submission response is unresolved; inspect it before retrying to prevent duplicate jobs')
        (root / 'logs').mkdir(exist_ok=True)
        # Explicit command options must not inherit unrelated sbatch defaults
        # (especially a GPU request on the CPU-only preparation stages).
        environment = {k: v for k, v in os.environ.items() if not k.startswith('SBATCH_')}
        environment.update(PICK_VENV=str(Path(plan['python']).parent.parent),
            PICK_REPO_ROOT=plan['repo'], PICK_PROJECT_ROOT=plan['project'],
            PICK_OUTPUT_ROOT=plan['output_root'], PICK_HF_HOME=plan['hf_home'])
        for stage in plan['stages']:
            name = stage['name']
            if inputs_only and name not in ('prepare-inputs', 'geometry'):
                continue
            if name in receipt['jobs']:
                continue
            ids = {key: value['job_id'] for key, value in receipt['jobs'].items()}
            command = sbatch_command(plan, stage, ids)
            receipt['pending'] = dict(stage=name, attempted_utc=utc(), command=command)
            atomic_json(path, receipt)
            result = runner(command, cwd=plan['repo'], env=environment, text=True, capture_output=True)
            require(result.returncode == 0, 'Submission failed or is ambiguous; pending receipt retained: ' + result.stderr.strip())
            job_id = result.stdout.strip().split(';')[0]
            require(re.fullmatch(r'[1-9][0-9]*', job_id) is not None, 'Unrecognized submission response; pending receipt retained')
            receipt['jobs'][name] = dict(job_id=job_id, submitted_utc=utc(), command=command)
            receipt['pending'] = None
            atomic_json(path, receipt)
            print(f'{name}: {job_id}', flush=True)
        return receipt


def finite_tree(value):
    if isinstance(value, dict):
        return all(finite_tree(v) for v in value.values())
    if isinstance(value, (tuple, list)):
        return all(finite_tree(v) for v in value)
    if isinstance(value, float):
        return math.isfinite(value)
    try:
        import torch
        if isinstance(value, torch.Tensor):
            return bool(torch.isfinite(value).all())
    except ImportError:
        pass
    return True


def verify_preset(root):
    cfg = read(Path(root) / 'resolved-config.json')
    require(all(cfg.get(k) == v for k, v in EXPECTED.items()), '512 preset differs from the frozen campaign configuration')
    request = read(Path(root) / 'request.json')
    require((request['train_pairs'], request['eval_pairs'], request['eval_samples']) == (1000, 200, 4), 'Split/sample counts changed')
    return cfg


def expected_arm_settings(arm):
    return dict(EXPECTED, lora_active_steps=None) if arm == 'dpo' else EXPECTED


def checkpoint_state(run, step, arm):
    import torch
    from distillation.integrity import verify_receipt
    directory = Path(run) / f'checkpoint-{step:06d}'
    verify_receipt(directory, 'checkpoint-integrity.json', required=(
        'pytorch_lora_weights.safetensors', 'training-state.pt', 'config.json'), allow_missing=False)
    require(read(directory / 'checkpoint-integrity.json').get('step') == step, 'Checkpoint step receipt mismatch')
    state = torch.load(directory / 'training-state.pt', map_location='cpu', weights_only=True)
    require(state['step'] == step and finite_tree(state), 'Non-finite or wrong-step checkpoint state')
    require(all(state['config'].get(k) == v for k, v in expected_arm_settings(arm).items()), 'Checkpoint is not this512 preset')
    moments = state['optimizer']['state']
    require(bool(moments) and all(float(v['step']) == step for v in moments.values()), 'Saved Adam counters differ from checkpoint step')
    return state


def runtime_projection(records, timing, walltime):
    require([r['step'] for r in records] == list(range(1, 11)), 'Benchmark must contain exactly steps1..10')
    require(all(finite_tree(r) for r in records), 'Non-finite benchmark log')
    require(finite_tree(timing), 'Non-finite benchmark timing receipt')
    seconds = [r['step_seconds'] for r in records]
    require(all(type(x) in (int, float) and x > 0 for x in seconds), 'Missing positive update timings')
    peaks = [r['peak_cuda_gib'] for r in records]
    gpu = timing.get('gpu') or {}
    memory = gpu.get('memory_gib', 0)
    require(timing.get('status') == 'complete' and timing.get('exit_code') == 0
            and type(memory) in (int, float) and memory > 0,
            'Benchmark timing/GPU receipt is incomplete')
    require(all(type(x) in (int, float) and 0 < x < memory for x in peaks), 'Invalid or exhausted observed GPU allocation')
    updates = timing.get('updates') or {}
    require(updates.get('before_last_step') == 0 and updates.get('after_last_step') == 10
            and updates.get('new_step_count') == 10, 'Benchmark did not start from fresh initialization')
    child_wall = timing.get('child_wall_seconds')
    require(type(child_wall) in (int, float) and child_wall > 0, 'Missing positive benchmark walltime')
    p90 = sorted(seconds)[8]
    overhead = max(0., child_wall - sum(seconds))
    remaining = EXPECTED['updates'] - 10
    estimate = statistics.mean(seconds) * remaining + len(EVAL_STEPS) * overhead
    cautious_step = max(p90, statistics.mean(seconds))
    guarded = 1.25 * (cautious_step * remaining + len(EVAL_STEPS) * overhead)
    longest_segment = 1.25 * (cautious_step * EXPECTED['checkpoint_every'] + overhead)
    return dict(mean_update_seconds=statistics.mean(seconds), p90_update_seconds=p90,
        observed_setup_validation_checkpoint_seconds=overhead, peak_cuda_gib=max(peaks), allocated_cuda_gib=memory,
        remaining_updates=remaining, estimated_remaining_seconds=estimate,
        guarded_remaining_seconds=guarded, requested_training_seconds=wall_seconds(walltime),
        guarded_longest_segment_seconds=longest_segment, within_requested_walltime=longest_segment <= wall_seconds(walltime),
        projection_note='Ten measured updates, startup overhead for each training allocation, and a 25% time allowance. The scheduler limit applies to one segment.')


def gate(plan):
    import torch
    from distillation.clipping_diagnostic import fingerprint_state
    root = Path(plan['paths']['root'])
    source = Path(plan['paths']['inputs'])
    verify_preset(source)
    geometry_hash = sha(source / 'geometry.pt')
    result = dict(status='ready', plan_sha256=fingerprint(plan), geometry_sha256=geometry_hash, arms={})
    initial_hash = None
    for arm in ARMS:
        run = Path(plan['paths']['runs'][arm])
        state = checkpoint_state(run, 10, arm)
        if arm == 'dpo':
            from distillation.dpo import verify_checkpoint
            record = read(run / 'dpo-config.json')
            verify_checkpoint(run / 'checkpoint-000010', record, require_state=True)
            require(record['source_files']['geometry.pt'] == geometry_hash, 'DPO is bound to another geometry')
        else:
            require(state['geometry_hash'] == geometry_hash, 'OT is bound to another geometry')
        initial = torch.load(run / 'initial-training-state.pt', map_location='cpu', weights_only=True)
        require(initial['step'] == 0 and not initial['optimizer']['state'] and finite_tree(initial), 'Initial adapter/optimizer is not fresh')
        require(all(initial['config'].get(k) == v for k, v in expected_arm_settings(arm).items()), 'Initial adapter configuration changed')
        adapter_hash = fingerprint_state(initial['adapter'])
        initial_hash = initial_hash or adapter_hash
        require(adapter_hash == initial_hash, 'Three arms did not start from identical fresh adapters')
        records = [json.loads(line) for line in (run / 'train.jsonl').read_text().splitlines() if line.strip()]
        stage = next(s for s in plan['stages'] if s['name'] == 'benchmark-' + arm)
        completed = read(root / 'stages' / (stage['name'] + '.json'))
        require(completed['status'] == 'complete', 'Benchmark stage did not complete')
        timing = read(completed['timing_receipt'])
        full = next(s for s in plan['stages'] if s['name'] == 'train-' + arm)
        projection = runtime_projection(records, timing, full['walltime'])
        result['arms'][arm] = dict(**projection, initial_adapter_sha256=adapter_hash,
            initial_state_sha256=sha(run / 'initial-training-state.pt'),
            checkpoint10_state_sha256=sha(run / 'checkpoint-000010/training-state.pt'),
            benchmark_log_sha256=sha(run / 'train.jsonl'), timing_receipt_sha256=sha(completed['timing_receipt']))
        if not projection['within_requested_walltime']:
            result['status'] = 'requested_walltime_too_short'
    atomic_json(root / 'benchmark-validation.json', result)
    require(result['status'] == 'ready', 'Observed timing projection exceeds a requested training walltime; automatic continuation stopped')
    return result


def command(plan, arguments):
    subprocess.run([plan['python'], '-B', '-u', *arguments], cwd=plan['repo'], check=True)


def verify_final(plan, arm):
    run = Path(plan['paths']['runs'][arm])
    for step in (10, *EVAL_STEPS):
        checkpoint_state(run, step, arm)
    rows = [json.loads(x) for x in (run / 'train.jsonl').read_text().splitlines() if x.strip()]
    require([r['step'] for r in rows] == list(range(1, 251)) and all(finite_tree(r) for r in rows),
            'Final training log must contain250 finite updates exactly once')
    atomic_json(run / 'status.json', dict(status='ready_for_evaluation', updates=250,
        campaign='fresh512', note='Full250-update budget completed; matched evaluation is a separate A6000 job.'))


def perform(plan, name):
    paths = plan['paths']
    inputs, root = Path(paths['inputs']), Path(paths['root'])
    stage = next(s for s in plan['stages'] if s['name'] == name)
    if plan.get('profile') == '16-images-10-steps':
        from cluster.public1k512_short import perform as perform_short
        return perform_short(plan, stage)
    arm = stage['arm']
    run = Path(paths['runs'][arm]) if arm else None
    if name == 'prepare-inputs':
        for filename, expected in plan['source_identity'].items():
            require(sha(Path(paths['source']) / filename) == expected, '256 source identity changed')
        command(plan, ['-m', 'distillation.prepare_resolution', '--source', paths['source'],
                       '--output', str(inputs), '--resolution', '512'])
        verify_preset(inputs)
    elif name == 'geometry':
        verify_preset(inputs)
        receipt = read(inputs / 'resolution-preparation.json')
        command(plan, ['-m', 'distillation.experiment', *receipt['geometry_arguments']])
        from distillation.config import Config
        from distillation.integrity import verify_geometry_receipt
        verify_geometry_receipt(inputs, Config.load(inputs / 'resolved-config.json'))
        require((inputs / 'geometry.complete').is_file(), 'Shared512 geometry marker is missing')
    elif name == 'prepare-arms':
        verify_preset(inputs)
        for method in ARMS:
            destination = paths['runs'][method]
            require(not Path(destination).exists(), 'Fresh512 run already exists: ' + method)
            if method == 'dpo':
                command(plan, ['-m', 'distillation.dpo', 'prepare', '--source', str(inputs), '--output', destination,
                    '--pairing-policy', 'bank_cover', '--preference-source', 'pickscore', '--beta', '5000',
                    '--learning-rate', '1e-5', '--updates', '250', '--accumulation-steps', '4',
                    '--checkpoint-every', str(EXPECTED['checkpoint_every'])])
            else:
                command(plan, ['cluster/fork_training.py', 'create', '--source', str(inputs), '--output', destination,
                    '--learning-rate', '1e-5', '--updates', '250', '--preservation-weight', str(WEIGHTS[method]),
                    '--accumulation-steps', '4', '--gradient-steps', str(EXPECTED['gradient_steps']), '--link-inputs'])
    elif name == 'benchmark-gate':
        gate(plan)
    elif name.startswith(('benchmark-', 'train-')):
        benchmark = name.startswith('benchmark-')
        if benchmark:
            require(not (run / 'initial-training-state.pt').exists() and not (run / 'train.jsonl').exists(),
                    'Benchmark must start from a new adapter and optimizer')
        elif stage['start'] == 10:
            ready = read(root / 'benchmark-validation.json')
            require(ready['status'] == 'ready' and ready['plan_sha256'] == fingerprint(plan), 'Benchmark gate did not authorize this continuation')
            evidence = ready['arms'][arm]
            require(sha(run / 'initial-training-state.pt') == evidence['initial_state_sha256'] and
                    sha(run / 'checkpoint-000010/training-state.pt') == evidence['checkpoint10_state_sha256'] and
                    sha(run / 'train.jsonl') == evidence['benchmark_log_sha256'], 'Saved benchmark state changed before continuation')
        if not benchmark:
            start = stage['start']
            require(Path((run / 'latest-checkpoint.txt').read_text().strip()).resolve() == run / f'checkpoint-{start:06d}',
                    f'Training continuation must resume update {start}')
        cap = '10' if benchmark else str(stage['stop'])
        if arm == 'dpo':
            command(plan, ['-m', 'distillation.dpo', 'train', '--output', str(run), '--resume', '--stop-after-updates', cap])
        else:
            command(plan, ['cluster/fork_training.py', 'run', str(run), '--stop-after-updates', cap])
        checkpoint_state(run, int(cap), arm)
        if int(cap) == EXPECTED['updates']:
            verify_final(plan, arm)
    elif name.startswith('evaluate-'):
        step = stage['stop']
        command(plan, ['-m', 'distillation.evaluate_checkpoints', '--source', str(inputs), '--run', str(run),
                       '--output', paths['evaluations'][arm], '--every', str(EXPECTED['checkpoint_every']),
                       '--through-step', str(step)])
        from distillation.integrity import verify_receipt
        target = Path(paths['evaluations'][arm]) / f'checkpoint-{step:06d}'
        verify_receipt(target, 'evaluation-integrity.json', required=(
            'evaluation.jsonl', 'evaluation-report.json', 'evaluation-contract.json', 'status.json'), allow_missing=False)
        report = read(target / 'evaluation-report.json')
        require(report['heldout_prompts'] == 200 and report['samples_per_prompt'] == 4, 'Evaluation coverage changed')
        require(read(target / 'status.json')['status'] == 'complete', 'Checkpoint evaluation is incomplete')
        if step == EVAL_STEPS[-1]:
            atomic_json(run / 'status.json', dict(status='complete', updates=step, campaign='fresh512',
                evaluated_checkpoints=list(EVAL_STEPS), matched_evaluation=str(Path(paths['evaluations'][arm]) / 'trajectory.json')))
    elif name == 'compare':
        from distillation.integrity import verify_receipt
        for method in ARMS:
            target = Path(paths['evaluations'][method]) / 'checkpoint-000250'
            verify_receipt(target, 'evaluation-integrity.json', required=(
                'evaluation.jsonl', 'evaluation-report.json', 'evaluation-contract.json', 'status.json'), allow_missing=False)
            report = read(target / 'evaluation-report.json')
            require(report['heldout_prompts'] == 200 and report['samples_per_prompt'] == 4, 'Evaluation coverage changed')
        for current, previous in [('dpo', 'ot-pres1e-2'), ('dpo', 'ot-pres5e-3'), ('ot-pres5e-3', 'ot-pres1e-2')]:
            command(plan, ['-m', 'distillation.compare_evaluations', '--current',
                str(Path(paths['evaluations'][current]) / 'checkpoint-000250'), '--source',
                str(Path(paths['evaluations'][previous]) / 'checkpoint-000250'), '--output',
                str(root / 'comparisons' / (current + '-minus-' + previous + '.json'))])
        command(plan, ['-m', 'distillation.plot_trajectories', '--pres001', paths['evaluations'][ARMS[0]],
            '--pres0005', paths['evaluations'][ARMS[1]], '--dpo', paths['evaluations']['dpo'], '--output', paths['comparison']])
    else:
        raise ValueError('Unknown stage')


def worker(plan, name):
    root = Path(plan['paths']['root'])
    stage = next(s for s in plan['stages'] if s['name'] == name)
    job = os.environ.get('SLURM_JOB_ID', '')
    require(re.fullmatch(r'[1-9][0-9]*', job) is not None, 'Worker must run inside its submitted Slurm allocation')
    # A fast CPU job can start before sbatch has returned its ID to submit().
    # The shared lock waits until the durable submission transaction finishes.
    with (root / '.submission.lock').open('r') as submission_lock:
        fcntl.flock(submission_lock, fcntl.LOCK_SH)
        submitted = read(root / 'submission.json')['jobs'].get(name)
    require(submitted and submitted['job_id'] == job, 'Worker job does not match the durable submission receipt')
    directory = root / 'stages'
    directory.mkdir(exist_ok=True)
    with (directory / (name + '.lock')).open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        path = directory / (name + '.json')
        require(not path.exists(), 'This stage already started; inspect it instead of duplicating execution')
        for dependency in stage['dependencies']:
            require(read(directory / (dependency + '.json'))['status'] == 'complete', 'Stage dependency did not complete')
        started = time.monotonic()
        receipt = dict(status='running', stage=name, job_id=job, plan_sha256=fingerprint(plan), started_utc=utc())
        atomic_json(path, receipt)
        try:
            timed = name.startswith(('benchmark-', 'train-', 'evaluate-')) and name != 'benchmark-gate'
            if timed:
                arm = stage['arm']
                timing = root / 'timings' / (name + '-' + job + '.json')
                receipt['timing_receipt'] = str(timing)
                atomic_json(path, receipt)
                phase = 'benchmark' if name.startswith('benchmark-') else 'train' if name.startswith('train-') else 'checkpoint-evaluation'
                scope = 'checkpoint_evaluation' if phase == 'checkpoint-evaluation' else 'training'
                command(plan, ['cluster/time_command.py', '--receipt', str(timing), '--run', plan['paths']['runs'][arm],
                    '--phase', phase, '--method', 'diffusion_dpo' if arm == 'dpo' else 'ot', '--scope', scope,
                    '--python', plan['python'], '--', plan['python'], '-B', '-u',
                    str(Path(plan['repo']) / 'cluster/public1k512.py'), 'perform', '--campaign', str(campaign_path(plan)), '--stage', name])
            else:
                perform(plan, name)
            receipt['status'] = 'complete'
        except BaseException as error:
            receipt.update(status='failed', error=f'{type(error).__name__}: {error}')
            raise
        finally:
            receipt.update(seconds=time.monotonic() - started, finished_utc=utc())
            atomic_json(path, receipt)


def inspect(path):
    plan = read(path)
    root = Path(plan['paths']['root'])
    receipt = read(root / 'submission.json') if (root / 'submission.json').exists() else {'jobs': {}}
    print('Campaign:', root)
    for stage in plan['stages']:
        name = stage['name']
        status = root / 'stages' / (name + '.json')
        value = read(status) if status.exists() else {}
        print(name, 'job=' + receipt['jobs'].get(name, {}).get('job_id', 'not-submitted'),
              'stage=' + value.get('status', 'not-started'))
        if value.get('error'):
            print(' ', value['error'])
    ids = [entry['job_id'] for entry in receipt['jobs'].values()]
    if ids:
        result = subprocess.run(['squeue', '-j', ','.join(ids), '-o', '%.18i %.35j %.2t %.12M %R'], text=True, capture_output=True)
        print(result.stdout or result.stderr)
    for filename in ('benchmark-validation.json',):
        if (root / filename).exists():
            print(json.dumps(read(root / filename), indent=2))
    for arm, directory in plan['paths']['evaluations'].items():
        trajectory = Path(directory) / 'trajectory.json'
        if trajectory.is_file():
            print(f'{arm} held-out results (mean and 95% prompt-bootstrap interval)')
            for point in read(trajectory)['evaluations']:
                print(f"Update {point['step']}")
                for metric in ('pickscore_gain', 'full_feature_drift_squared', 'preservation_squared',
                               'projected_drift_squared', 'paired_pixel_mse'):
                    if metric in point['metrics']:
                        value = point['metrics'][metric]
                        lo, hi = value['ci95']
                        print(f"  {metric}  {value['mean']:.6g}  [{lo:.6g}, {hi:.6g}]")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('plan', 'submit', 'inspect', 'worker', 'perform'))
    parser.add_argument('--campaign', type=Path)
    parser.add_argument('--stage')
    parser.add_argument('--inputs-only', action='store_true', help='Submit only input preparation and frozen reference generation')
    args = parser.parse_args()
    if args.inputs_only and args.action != 'submit':
        parser.error('--inputs-only requires submit')
    if args.action in ('plan', 'submit'):
        plan = build_plan()
        if args.action == 'plan':
            print(json.dumps(plan, indent=2))
        else:
            receipt = submit(plan, inputs_only=args.inputs_only)
            print('Recorded jobs:', len(receipt['jobs']))
    else:
        project = Path(os.environ.get('PICK_PROJECT_ROOT', str(REPO)))
        output_root = Path(os.environ.get('PICK_OUTPUT_ROOT', str(project / 'output')))
        path = args.campaign or Path(os.environ.get('PICK_512_ROOT', str(output_root / 'public1k512-20step-ot-last4'))) / 'campaign.json'
        if args.action == 'inspect':
            inspect(path)
        else:
            require(bool(args.stage), 'Worker requires --stage')
            plan = load_campaign(path)
            (worker if args.action == 'worker' else perform)(plan, args.stage)


if __name__ == '__main__':
    main()
