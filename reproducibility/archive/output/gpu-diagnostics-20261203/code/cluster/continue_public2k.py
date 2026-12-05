#!/usr/bin/env python3
"""Queue the stopped-writer 1k/2k reduction, short benchmarks and timing only.

Each stage runs once. After a failed or uncertain submission, inspect its saved
log and receipts; this tool deliberately refuses an automatic retry.
"""
import argparse
import datetime
import getpass
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import shlex
import subprocess
import tarfile
import tempfile


ARCHIVE_FILES = frozenset('''cluster/stop_geometry_at.py
cluster/subset_public2k.sbatch
cluster/public2k64_reduce.sh
cluster/public5k64_env.sh
cluster/public5k64.sh
cluster/public5k64_gpu.sbatch
cluster/public5k64_dpo.sh
cluster/dpo_public5k64.sbatch
cluster/public5k64_comparison.sh
cluster/time_command.py
cluster/variant.sbatch
cluster/checkpoint_benchmark.sbatch
cluster/plot_comparison.sbatch
cluster/estimate_public5k_runtime.py
distillation/subset_public_banks.py
distillation/anchor_cache_transfer.py
distillation/configs/public2k64-inputs-256-min14-fp32.json
distillation/configs/public1k64-inputs-256-min14-fp32.json
distillation/evaluate_checkpoints.py
distillation/plot_trajectories.py
docs/PUBLIC_2K_REDUCTION.md
docs/THREE_ARM_TIMING_AND_PLOTS.md
docs/PUBLIC_5K_DPO_COMPARISON.md'''.splitlines())
OLD_INPUT_NAME = 'public5k64-inputs-256-min14-fp32'
JOB_LINE = re.compile(r'^(Subset preparation|Subset geometry|Variant preparation|Benchmark|DPO benchmark|Checkpoint-(?:10|20) evaluation): ([0-9]+)$')


def utc():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def experiment_prefix(train_prompts):
    if type(train_prompts) is not int or train_prompts not in (1000, 2000):
        raise ValueError('train_prompts must be 1000 or 2000')
    return 'public1k64' if train_prompts == 1000 else 'public2k64'


def input_name(train_prompts):
    return experiment_prefix(train_prompts) + '-inputs-256-min14-fp32'


def run_names(train_prompts):
    prefix = experiment_prefix(train_prompts)
    return tuple(prefix + '-' + arm + '-256-min14-fp32' for arm in (
        'pres1e-2', 'pres5e-3', 'dpo-cover-beta5000-lr1e-5'))


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def safe_path(root, relative):
    """Reject every symlink component, including broken links and the leaf."""
    rel = PurePosixPath(str(relative))
    if rel.is_absolute() or not rel.parts or any(p in ('..', '.') for p in rel.parts):
        raise ValueError('Unsafe relative path')
    current = Path(root)
    for component in rel.parts:
        current = current / component
        if current.is_symlink():
            raise ValueError(f'Refusing symlink component: {current}')
    if not current.resolve().is_relative_to(Path(root).resolve()):
        raise ValueError('Path escapes the repository')
    return current


def atomic_bytes(path, data, mode=0o600):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix='.' + path.name + '-', dir=path.parent)
    try:
        with os.fdopen(fd, 'wb') as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        os.chmod(name, mode)
        os.replace(name, path)
    finally:
        if os.path.exists(name):
            os.unlink(name)


def atomic_json(path, value):
    atomic_bytes(path, (json.dumps(value, indent=2, sort_keys=True) + '\n').encode())


def read_archive(path, expected):
    if sha(path) != expected:
        raise ValueError('Archive SHA256 differs from the authorized archive')
    contents = {}
    with tarfile.open(path, 'r:gz') as archive:
        for member in archive:
            name = member.name
            if (name not in ARCHIVE_FILES or name in contents or not member.isfile()
                    or not 0 <= member.size <= 4 * 1024 * 1024):
                raise ValueError('Unexpected, duplicate, linked or oversized archive member')
            stream = archive.extractfile(member)
            data = stream.read() if stream is not None else None
            if data is None or len(data) != member.size:
                raise ValueError('Incomplete archive member')
            contents[name] = (data, member.mode & 0o777)
    if set(contents) != ARCHIVE_FILES or sha(path) != expected:
        raise ValueError('Archive contents are incomplete or changed while reading')
    return contents


def snapshot_targets(repo, names):
    result = {}
    for name in sorted(names):
        path = safe_path(repo, name)
        if path.exists() and not path.is_file():
            raise ValueError(f'Expected an ordinary source file: {name}')
        result[name] = sha(path) if path.exists() else None
    return result


def active_jobs(runner=subprocess.run):
    result = runner(['squeue', '--noheader', '--user=' + getpass.getuser(),
                     '--format=%i|%j|%T'], capture_output=True, text=True, check=False)
    if result.returncode:
        raise RuntimeError('Cannot verify the current Slurm queue: ' + result.stderr.strip())
    rows = []
    for line in result.stdout.splitlines():
        if not line.strip():
            continue
        fields = [part.strip() for part in line.split('|')]
        if len(fields) != 3 or not fields[0]:
            raise ValueError('Unexpected squeue output')
        rows.append(dict(id=fields[0], name=fields[1], state=fields[2]))
    return rows


def check_duplicates(repo, jobs, *, train_prompts=2000, allow_inputs=False, own_job=None):
    for job in jobs:
        if job['id'] == own_job:
            continue
        if any(token in job['name'].lower() for token in ('public1k', 'public2k', 'subset', 'benchmark')):
            raise ValueError('Potential duplicate Slurm job: ' + json.dumps(job))
    runs = run_names(train_prompts)
    names = list(runs) + [name + '-benchmark-evaluation' for name in runs]
    if not allow_inputs:
        names.append(input_name(train_prompts))
    for name in names:
        path = safe_path(repo, 'output/' + name)
        if path.exists():
            raise ValueError(f'Existing output requires inspection before submission: {name}')


def clean_environment(args):
    env = dict(os.environ)
    for key in list(env):
        if (key.startswith(('SBATCH_', 'PICK_PUBLIC_', 'PICK_PUBLIC5K_', 'PICK_DPO_', 'PICK_SUBSET_', 'PICK_TRAIN_'))
                or key in ('PICK_PUBLIC_IMAGES', 'PICK_COMPARISON_PLOTS')):
            env.pop(key)
    env.update(PICK_ACCOUNT=args.account, PICK_PARTITION=args.partition,
               PICK_PUBLIC_TRAIN_PROMPTS=str(args.train_prompts), PICK_PUBLIC5K_MIN_TEACHER_IMAGES='14',
               PICK_PUBLIC_ACCUMULATION_STEPS='4' if args.train_prompts == 1000 else '8',
               PICK_PUBLIC_UPDATES='250',
               PICK_BENCHMARK_UPDATES=str(args.benchmark_updates),
               PICK_PUBLIC5K_TEACHER_POLICY='student_resolution', PICK_PUBLIC5K_GPU_TYPE=args.gpu_type,
               PICK_REPO_ROOT=str(args.repo), PICK_PROJECT_ROOT=str(args.repo),
               PICK_OUTPUT_ROOT=str(args.repo / 'output'), PICK_VENV=str(args.repo / '.venv'),
               PYTHONUNBUFFERED='1')
    return env


def request_record(args):
    return {key: str(getattr(args, key)) for key in (
        'repo', 'archive', 'archive_sha256', 'old_job_id', 'watcher_job_id',
        'receipt_root', 'account', 'partition', 'gpu_type', 'train_prompts', 'benchmark_updates')}


def stage_command(args, stage):
    command = ['python3', '-u', str(args.repo / 'cluster/continue_public2k.py'), '--stage', stage]
    for key, value in request_record(args).items():
        command.extend(['--' + key.replace('_', '-'), value])
    return command


def submit_stage(args, stage, dependency, record, save, runner=subprocess.run):
    prefix = experiment_prefix(args.train_prompts)
    command = ['sbatch', '--parsable', '--account=' + args.account,
               '--partition=' + args.partition, '--nodes=1', '--ntasks=1', '--cpus-per-task=1',
               '--mem=4G', '--time=01:00:00', '--no-requeue', '--kill-on-invalid-dep=yes',
               '--dependency=' + dependency, '--chdir=' + str(args.repo), '--export=ALL',
               '--job-name=' + prefix + '-cont-' + stage,
               '--output=' + str(args.repo / ('logs/' + prefix + '-cont-' + stage + '-%j.out')),
               '--wrap=' + shlex.join(stage_command(args, stage))]
    record['pending_submission'] = dict(stage=stage, dependency=dependency, started_utc=utc(), command=command)
    save()
    print('Submitting: ' + shlex.join(command), flush=True)
    result = runner(command, cwd=args.repo, env=clean_environment(args), capture_output=True, text=True, check=False)
    record['last_submission_stdout'] = result.stdout
    record['last_submission_stderr'] = result.stderr
    save()
    if result.returncode:
        raise RuntimeError('Slurm submission failed; inspect the saved response before any retry')
    match = re.fullmatch(r'([0-9]+)(?:;[^\s]+)?\s*', result.stdout)
    if not match:
        raise ValueError('Uncertain Slurm submission response; inspect the queue before any retry')
    job_id = match.group(1)
    record.setdefault('submitted_jobs', []).append(dict(label=stage + ' coordinator', id=job_id, command=command))
    record.pop('pending_submission', None)
    save()
    print(f'{stage.capitalize()} coordinator: {job_id}', flush=True)
    return job_id


def run_logged(args, command, record, save):
    log = args.receipt_root / (args.stage + '.child.log')
    record['child_command'] = command
    record['child_log'] = str(log)
    save()
    with log.open('x') as output:
        process = subprocess.Popen(command, cwd=args.repo, env=clean_environment(args),
                                   stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        assert process.stdout is not None
        with process.stdout:
            for line in process.stdout:
                print(line, end='', flush=True)
                output.write(line)
                output.flush()
                match = JOB_LINE.fullmatch(line.strip())
                if match:
                    os.fsync(output.fileno())
                    record.setdefault('submitted_jobs', []).append(dict(label=match.group(1), id=match.group(2)))
                    save()
        code = process.wait()
    record['child_exit_code'] = code
    save()
    if code:
        raise RuntimeError(f'Child launcher exited {code}; partial submissions are retained in the stage receipt')
    return log.read_text()


def unique_ids(record, label, expected):
    ids = [row['id'] for row in record.get('submitted_jobs', []) if row['label'] == label]
    if len(ids) != expected or len(set(ids)) != expected:
        raise ValueError(f'Expected exactly {expected} distinct {label} submission IDs; do not blindly resubmit')
    return ids


def install_archive(args, snapshot, record, save):
    contents = read_archive(args.archive, args.archive_sha256)
    if snapshot_targets(args.repo, contents) != snapshot:
        raise ValueError('A source target changed since queueing; no archive files were installed')
    # Save all originals before replacing any source file. Every replacement is
    # atomic; an interrupted multi-file install is recorded and never retried.
    for name in sorted(contents):
        target = safe_path(args.repo, name)
        if target.exists():
            backup = safe_path(args.receipt_root, 'backup/' + name)
            if backup.exists():
                raise ValueError('Unexpected existing source backup')
            atomic_bytes(backup, target.read_bytes(), target.stat().st_mode & 0o777)
    record['backup_complete'] = True
    save()
    for name, (data, mode) in sorted(contents.items()):
        target = safe_path(args.repo, name)
        if (sha(target) if target.exists() else None) != snapshot[name]:
            raise ValueError('Source changed during installation; inspect the partial-install receipt')
        atomic_bytes(target, data, mode)
        record.setdefault('installed_files', []).append(name)
        save()
    record['installed_sha256'] = snapshot_targets(args.repo, contents)
    save()


def execute_stage(args, record, save):
    if args.stage == 'queue':
        contents = read_archive(args.archive, args.archive_sha256)
        check_duplicates(args.repo, active_jobs(), train_prompts=args.train_prompts)
        record['request'] = request_record(args)
        record['controller_sha256'] = sha(args.repo / 'cluster/continue_public2k.py')
        record['target_snapshot'] = snapshot_targets(args.repo, contents)
        save()
        dependency = f'afterany:{args.old_job_id},afterok:{args.watcher_job_id}'
        submit_stage(args, 'prepare', dependency, record, save)
        return

    queued = json.loads((args.receipt_root / 'queue.status.json').read_text())
    if queued.get('request') != request_record(args) or queued.get('status') != 'complete':
        raise ValueError('Missing, failed or mismatched original queue receipt')
    if sha(args.repo / 'cluster/continue_public2k.py') != queued['controller_sha256']:
        raise ValueError('Continuation controller changed after submission')
    if args.stage == 'prepare':
        jobs = active_jobs()
        if any(job['id'] == str(args.old_job_id) or job['name'] == 'public5k64-geometry' for job in jobs):
            raise ValueError('The old geometry writer is still active; source files were not changed')
        check_duplicates(args.repo, jobs, train_prompts=args.train_prompts, own_job=os.environ.get('SLURM_JOB_ID'))
        cache = 'output/' + OLD_INPUT_NAME + '/geometry-anchors/original-compact/'
        for index in range(args.train_prompts):
            path = safe_path(args.repo, cache + f'{index:06d}.pt')
            if not path.is_file() or path.stat().st_size == 0:
                raise ValueError(f'Expected saved training anchor is missing or empty: {index}')
        install_archive(args, queued['target_snapshot'], record, save)
        run_logged(args, ['bash', 'cluster/public2k64_reduce.sh'], record, save)
        unique_ids(record, 'Subset preparation', 1)
        geometry = unique_ids(record, 'Subset geometry', 1)[0]
        submit_stage(args, 'benchmark', 'afterok:' + geometry, record, save)
    elif args.stage == 'benchmark':
        previous = json.loads((args.receipt_root / 'prepare.status.json').read_text())
        if previous.get('status') != 'complete':
            raise ValueError('Preparation coordinator did not complete')
        if snapshot_targets(args.repo, ARCHIVE_FILES) != previous.get('installed_sha256'):
            raise ValueError('Installed source changed before benchmarks')
        check_duplicates(args.repo, active_jobs(), train_prompts=args.train_prompts,
                         allow_inputs=True, own_job=os.environ.get('SLURM_JOB_ID'))
        inputs = safe_path(args.repo, 'output/' + input_name(args.train_prompts))
        marker = safe_path(args.repo, str(inputs.relative_to(args.repo) / 'geometry.complete'))
        status = safe_path(args.repo, str(inputs.relative_to(args.repo) / 'status.json'))
        if not marker.is_file() or json.loads(status.read_text()).get('status') != 'ready_for_training':
            raise ValueError('Reduced shared geometry is not ready for training')
        run_logged(args, ['bash', 'cluster/public5k64_comparison.sh', 'benchmark'], record, save)
        unique_ids(record, 'Benchmark', 2)
        unique_ids(record, 'DPO benchmark', 1)
        expected_evaluation_label = f'Checkpoint-{args.benchmark_updates} evaluation'
        evaluations = unique_ids(record, expected_evaluation_label, 3)
        if any(row['label'].startswith('Checkpoint-') and row['label'] != expected_evaluation_label
               for row in record['submitted_jobs']):
            raise ValueError('Mixed benchmark checkpoint lengths were submitted; inspect partial jobs')
        submit_stage(args, 'timing', 'afterok:' + ':'.join(evaluations), record, save)
    else:
        previous = json.loads((args.receipt_root / 'benchmark.status.json').read_text())
        if previous.get('status') != 'complete':
            raise ValueError('Benchmark coordinator did not complete')
        prepared = json.loads((args.receipt_root / 'prepare.status.json').read_text())
        if (prepared.get('status') != 'complete'
                or snapshot_targets(args.repo, ARCHIVE_FILES) != prepared.get('installed_sha256')):
            raise ValueError('Installed source changed before the timing report')
        text = run_logged(args, ['bash', 'cluster/public5k64_comparison.sh', 'timing'], record, save)
        report = json.loads(text)
        if report.get('training_benchmarks_ready') is not True or report.get('matched_evaluation_benchmarks') is not True:
            raise ValueError('Training or matched evaluation timings are incomplete; inspect the saved report')
        output = safe_path(args.repo, 'output/' + experiment_prefix(args.train_prompts) + '-runtime.json')
        if output.exists():
            raise ValueError('Runtime output already exists; preserved without replacement')
        atomic_json(output, report)
        record['runtime_report'] = str(output)
        record['runtime_sha256'] = sha(output)
        save()
        print('BENCHMARK TIMING COMPLETE: ' + str(output), flush=True)


def run_stage(args):
    experiment_prefix(args.train_prompts)
    if type(args.benchmark_updates) is not int or args.benchmark_updates not in (10, 20):
        raise ValueError('benchmark_updates must be 10 or 20')
    args.repo = Path(args.repo).absolute()
    if args.repo.is_symlink() or not args.repo.is_dir():
        raise ValueError('Repository must be an existing ordinary directory')
    args.repo = args.repo.resolve()
    for key in ('archive', 'receipt_root'):
        value = Path(getattr(args, key)).absolute()
        if not value.is_relative_to(args.repo):
            raise ValueError(key + ' must be inside the repository')
        setattr(args, key, safe_path(args.repo, str(value.relative_to(args.repo))))
    if not re.fullmatch(r'[0-9a-f]{64}', args.archive_sha256):
        raise ValueError('Expected archive SHA256 must be lowercase hexadecimal')
    if any(not re.fullmatch(r'[A-Za-z0-9_][A-Za-z0-9_.-]*', value)
           for value in (args.account, args.partition, args.gpu_type)):
        raise ValueError('Unsafe account, partition or GPU type')
    if args.old_job_id <= 0 or args.watcher_job_id <= 0 or args.old_job_id == args.watcher_job_id:
        raise ValueError('Old job and watcher IDs must be distinct positive integers')
    args.receipt_root.mkdir(parents=True, exist_ok=True)
    safe_path(args.repo, 'logs').mkdir(exist_ok=True)
    attempt = safe_path(args.receipt_root, args.stage + '.attempt.json')
    record = dict(schema_version=1, stage=args.stage, status='running', started_utc=utc(),
                  slurm_job_id=os.environ.get('SLURM_JOB_ID'), submitted_jobs=[])
    # O_EXCL is the durable once-only guard. Even an uncertain failed submission
    # consumes this attempt; deleting markers is not an automatic recovery step.
    with attempt.open('x') as stream:
        json.dump(record, stream)
        stream.flush()
        os.fsync(stream.fileno())
    status_path = safe_path(args.receipt_root, args.stage + '.status.json')
    def save():
        atomic_json(status_path, record)
    save()
    try:
        execute_stage(args, record, save)
        record.update(status='complete', finished_utc=utc())
        save()
    except BaseException as error:
        record.update(status='failed', finished_utc=utc(), error=f'{type(error).__name__}: {error}')
        save()
        raise
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage', choices=('queue', 'prepare', 'benchmark', 'timing'), required=True)
    parser.add_argument('--repo', type=Path, required=True)
    parser.add_argument('--archive', type=Path, required=True)
    parser.add_argument('--archive-sha256', required=True)
    parser.add_argument('--old-job-id', type=int, required=True)
    parser.add_argument('--watcher-job-id', type=int, required=True)
    parser.add_argument('--receipt-root', type=Path, required=True)
    parser.add_argument('--account', required=True)
    parser.add_argument('--partition', required=True)
    parser.add_argument('--gpu-type', default='h200nvl')
    parser.add_argument('--train-prompts', type=int, choices=(1000, 2000), default=2000)
    parser.add_argument('--benchmark-updates', type=int, choices=(10, 20), default=20)
    args = parser.parse_args()
    try:
        run_stage(args)
    except Exception as error:
        parser.exit(1, f'{type(error).__name__}: {error}\nInspect saved receipts and existing jobs before retrying.\n')


if __name__ == '__main__':
    main()
