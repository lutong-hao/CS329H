#!/usr/bin/env python3
"""Once-only 1k benchmark continuation after shared geometry.

Submits ten optimizer updates per method, matched evaluations, then a timing
report. It never submits full training or changes prepared data/source files.
"""
import argparse
import json
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cluster.continue_public2k import atomic_json, safe_path, sha, snapshot_targets, utc, unique_ids, JOB_LINE, active_jobs


def input_name(eval_prompts=250):
    return f'public1k64-inputs-256-min14-dev{eval_prompts}-fp32'


def run_names(eval_prompts=250):
    return tuple(f'public1k64-{arm}-256-min14-dev{eval_prompts}-fp32' for arm in (
        'pres1e-2', 'pres5e-3', 'dpo-cover-beta5000-lr1e-5'))


def runtime_name(eval_prompts=250):
    return f'public1k64-dev{eval_prompts}-runtime.json'


INPUT_NAME = input_name()
RUN_NAMES = run_names()
PINNED_FILES = (
    'cluster/benchmark_after_geometry.py', 'cluster/continue_public2k.py', 'cluster/env.sh',
    'cluster/public5k64_env.sh', 'cluster/public5k64.sh', 'cluster/public5k64_dpo.sh',
    'cluster/public5k64_comparison.sh', 'cluster/public5k64_gpu.sbatch',
    'cluster/variant_prepare.sbatch', 'cluster/variant.sbatch', 'cluster/fork_training.py',
    'cluster/dpo_public5k64.sbatch', 'cluster/checkpoint_benchmark.sbatch',
    'cluster/time_command.py', 'cluster/estimate_public5k_runtime.py',
)


def pinned_files(eval_prompts=250):
    return PINNED_FILES + ('distillation/configs/' + input_name(eval_prompts) + '.json',)


def environment(args):
    env = dict(os.environ)
    for key in list(env):
        if key.startswith(('SBATCH_', 'PICK_PUBLIC_', 'PICK_PUBLIC5K_', 'PICK_DPO_', 'PICK_TRAIN_', 'PICK_SUBSET_')):
            env.pop(key)
    env.update(PICK_ACCOUNT=args.account, PICK_PARTITION=args.partition,
        PICK_REPO_ROOT=str(args.repo), PICK_PROJECT_ROOT=str(args.repo),
        PICK_OUTPUT_ROOT=str(args.repo / 'output'), PICK_VENV=str(args.repo / '.venv'),
        PICK_PUBLIC_TRAIN_PROMPTS='1000', PICK_PUBLIC_EVAL_PROMPTS=str(args.eval_prompts),
        PICK_PUBLIC_ACCUMULATION_STEPS='4', PICK_PUBLIC_UPDATES='250', PICK_BENCHMARK_UPDATES='10',
        PICK_PUBLIC5K_MIN_TEACHER_IMAGES='14', PICK_PUBLIC5K_TEACHER_POLICY='student_resolution',
        PICK_PUBLIC5K_GPU_TYPE=args.gpu_type, PYTHONUNBUFFERED='1')
    return env


def request(args):
    return {key: str(getattr(args, key)) for key in (
        'repo', 'geometry_job_id', 'receipt_root', 'account', 'partition', 'gpu_type', 'eval_prompts')}


def source_snapshot(repo, eval_prompts=250):
    # Pin all Python model/training/evaluation modules as well as the launching
    # scripts; tests, artifacts, active logs and shared datasets are not scanned.
    names = set(pinned_files(eval_prompts))
    names.update(str(path.relative_to(repo)) for path in (repo / 'distillation').rglob('*.py'))
    result = snapshot_targets(repo, names)
    if any(value is None for value in result.values()):
        raise ValueError('Required benchmark source file is missing')
    return result


def check_outputs(repo, eval_prompts=250):
    runs = run_names(eval_prompts)
    for name in list(runs) + [name + '-benchmark-evaluation' for name in runs] + [runtime_name(eval_prompts)]:
        if safe_path(repo, 'output/' + name).exists():
            raise ValueError('Existing benchmark output requires inspection: ' + name)


def check_jobs(jobs, geometry_id, own_id=None, *, require_geometry_stopped=False):
    for job in jobs:
        if job['id'] == own_id:
            continue
        if job['id'] == str(geometry_id):
            if require_geometry_stopped:
                raise ValueError('The shared geometry job has not left the queue')
            if job['name'] != 'public1k64-geometry':
                raise ValueError('Dependency ID is not the expected geometry job')
            continue
        name = job['name'].lower()
        if (('public1k' in name or 'public2k' in name) and
                any(token in name for token in ('benchmark', '-eval', 'cont-', 'variant', '-train'))):
            raise ValueError('Possible duplicate training/evaluation coordinator: ' + json.dumps(job))
        if require_geometry_stopped and name == 'public1k64-geometry':
            raise ValueError('Another geometry writer may still be active')


def require_inputs(repo, eval_prompts=250):
    inputs = safe_path(repo, 'output/' + input_name(eval_prompts))
    status = safe_path(inputs, 'status.json')
    marker = safe_path(inputs, 'geometry.complete')
    if not marker.is_file() or json.loads(status.read_text()).get('status') != 'ready_for_training':
        raise ValueError(f'The 1k/{eval_prompts} shared geometry is not ready for training')
    document = json.loads(safe_path(inputs, 'request.json').read_text())
    if (document.get('train_pairs'), document.get('eval_pairs'), document.get('eval_samples')) != (1000, eval_prompts, 4):
        raise ValueError(f'Geometry request does not specify 1000 training / {eval_prompts} development / 4 evaluation samples')
    config = json.loads(safe_path(inputs, 'resolved-config.json').read_text())
    expected = dict(accumulation_steps=4, updates=250, student_resolution=256, student_steps=10,
                    gradient_steps=10, precision='fp32', strict_numerics=True)
    if any(config.get(key) != value for key, value in expected.items()):
        raise ValueError('Geometry configuration differs from the authorized benchmark profile')


def command(args, stage):
    result = ['python3', '-u', str(args.repo / 'cluster/benchmark_after_geometry.py'), '--stage', stage]
    for key, value in request(args).items():
        result.extend(['--' + key.replace('_', '-'), value])
    return result


def submit(args, stage, dependency, record, save, runner=subprocess.run):
    argv = ['sbatch', '--parsable', '--account=' + args.account, '--partition=' + args.partition,
        '--nodes=1', '--ntasks=1', '--cpus-per-task=1', '--mem=4G', '--time=01:00:00',
        '--no-requeue', '--kill-on-invalid-dep=yes', '--dependency=' + dependency,
        '--chdir=' + str(args.repo), '--export=ALL', f'--job-name=public1k64-dev{args.eval_prompts}-cont-' + stage,
        '--output=' + str(args.repo / (f'logs/public1k64-dev{args.eval_prompts}-cont-' + stage + '-%j.out')),
        '--wrap=' + shlex.join(command(args, stage))]
    record['pending_submission'] = dict(stage=stage, command=argv, started_utc=utc())
    save()
    print('Submitting: ' + shlex.join(argv), flush=True)
    result = runner(argv, cwd=args.repo, env=environment(args), capture_output=True, text=True, check=False)
    record['submission_response'] = dict(stdout=result.stdout, stderr=result.stderr, exit_code=result.returncode)
    save()
    match = re.fullmatch(r'([0-9]+)(?:;[^\s]+)?\s*', result.stdout)
    if result.returncode or not match:
        raise RuntimeError('Failed or uncertain Slurm response; inspect existing jobs before retrying')
    job_id = match.group(1)
    record.setdefault('submitted_jobs', []).append(dict(label=stage + ' coordinator', id=job_id, command=argv))
    record.pop('pending_submission', None)
    save()
    print(f'{stage.capitalize()} coordinator: {job_id}', flush=True)
    return job_id


def child(args, action, record, save):
    argv = ['bash', 'cluster/public5k64_comparison.sh', action]
    log = safe_path(args.receipt_root, args.stage + '.child.log')
    stderr = safe_path(args.receipt_root, args.stage + '.stderr.log')
    record.update(child_command=argv, child_log=str(log), child_stderr=str(stderr))
    save()
    print('Running: ' + shlex.join(argv), flush=True)
    with log.open('x') as output, stderr.open('x') as errors:
        process = subprocess.Popen(argv, cwd=args.repo, env=environment(args),
            stdout=subprocess.PIPE, stderr=errors, text=True)
        assert process.stdout is not None
        with process.stdout:
            for line in process.stdout:
                print(line, end='', flush=True)
                output.write(line)
                output.flush()
                match = JOB_LINE.fullmatch(line.strip())
                if match:
                    os.fsync(output.fileno())
                    record['submitted_jobs'].append(dict(label=match.group(1), id=match.group(2)))
                    save()
        record['child_exit_code'] = process.wait()
    save()
    if record['child_exit_code']:
        raise RuntimeError('Launcher failed; preserve partial job submissions and inspect the saved stderr log')
    return log.read_text()


def execute(args, record, save):
    if args.stage == 'queue':
        check_outputs(args.repo, args.eval_prompts)
        jobs = active_jobs()
        check_jobs(jobs, args.geometry_job_id)
        if not any(job['id'] == str(args.geometry_job_id) for job in jobs):
            require_inputs(args.repo, args.eval_prompts)
        record.update(request=request(args), source_sha256=source_snapshot(args.repo, args.eval_prompts))
        save()
        submit(args, 'benchmark', 'afterok:' + str(args.geometry_job_id), record, save)
        return
    queued = json.loads(safe_path(args.receipt_root, 'queue.status.json').read_text())
    if queued.get('status') != 'complete' or queued.get('request') != request(args):
        raise ValueError('Queue receipt is incomplete or belongs to another request')
    if queued.get('source_sha256') != source_snapshot(args.repo, args.eval_prompts):
        raise ValueError('Pinned benchmark source code changed after submission')
    if args.stage == 'benchmark':
        check_jobs(active_jobs(), args.geometry_job_id, os.environ.get('SLURM_JOB_ID'), require_geometry_stopped=True)
        check_outputs(args.repo, args.eval_prompts)
        require_inputs(args.repo, args.eval_prompts)
        child(args, 'benchmark', record, save)
        unique_ids(record, 'Benchmark', 2)
        unique_ids(record, 'DPO benchmark', 1)
        evaluations = unique_ids(record, 'Checkpoint-10 evaluation', 3)
        if any(row['label'] == 'Checkpoint-20 evaluation' for row in record['submitted_jobs']):
            raise ValueError('Unexpected checkpoint-20 jobs were submitted; inspect partial submissions')
        submit(args, 'timing', 'afterok:' + ':'.join(evaluations), record, save)
    else:
        previous = json.loads(safe_path(args.receipt_root, 'benchmark.status.json').read_text())
        if previous.get('status') != 'complete':
            raise ValueError('Benchmark coordinator did not complete')
        report = json.loads(child(args, 'timing', record, save))
        if (report.get('training_benchmarks_ready') is not True
                or report.get('matched_evaluation_benchmarks') is not True
                or not any((row.get('training_prompts'), row.get('development_prompts'),
                            row.get('development_samples_per_prompt')) == (1000, args.eval_prompts, 4)
                           for row in report.get('scenarios', []))):
            raise ValueError(f'Timing report does not confirm all matched 1k/{args.eval_prompts} benchmarks')
        output = safe_path(args.repo, 'output/' + runtime_name(args.eval_prompts))
        if output.exists():
            raise ValueError('Existing runtime report is preserved; inspect before retrying')
        atomic_json(output, report)
        record.update(runtime_report=str(output), runtime_sha256=sha(output))
        print('BENCHMARK TIMING COMPLETE: ' + str(output), flush=True)


def run(args):
    if args.eval_prompts not in (200, 250):
        raise ValueError('Development prompt count must be 200 or 250')
    args.repo = Path(args.repo).resolve()
    args.receipt_root = Path(args.receipt_root).absolute()
    if not args.repo.is_dir() or not args.receipt_root.is_relative_to(args.repo):
        raise ValueError('Use an existing repository and a receipt directory inside it')
    args.receipt_root = safe_path(args.repo, str(args.receipt_root.relative_to(args.repo)))
    if args.geometry_job_id <= 0 or args.gpu_type != 'h200nvl':
        raise ValueError('Specify a positive geometry job ID and the h200nvl GPU profile')
    if any(not re.fullmatch(r'[A-Za-z0-9_][A-Za-z0-9_.-]*', value) for value in (args.account, args.partition)):
        raise ValueError('Invalid Slurm account or partition')
    args.receipt_root.mkdir(parents=True, exist_ok=True)
    safe_path(args.repo, 'logs').mkdir(exist_ok=True)
    record = dict(schema_version=1, stage=args.stage, status='running', started_utc=utc(),
                  slurm_job_id=os.environ.get('SLURM_JOB_ID'), submitted_jobs=[])
    with safe_path(args.receipt_root, args.stage + '.attempt.json').open('x') as stream:
        json.dump(record, stream)
        stream.flush()
        os.fsync(stream.fileno())
    def save():
        atomic_json(safe_path(args.receipt_root, args.stage + '.status.json'), record)
    save()
    try:
        execute(args, record, save)
        record.update(status='complete', finished_utc=utc())
        save()
    except BaseException as error:
        record.update(status='failed', finished_utc=utc(), error=f'{type(error).__name__}: {error}')
        save()
        raise
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage', choices=('queue', 'benchmark', 'timing'), required=True)
    parser.add_argument('--repo', type=Path, required=True)
    parser.add_argument('--geometry-job-id', type=int, required=True)
    parser.add_argument('--receipt-root', type=Path, required=True)
    parser.add_argument('--account', required=True)
    parser.add_argument('--partition', required=True)
    parser.add_argument('--gpu-type', default='h200nvl')
    parser.add_argument('--eval-prompts', type=int, choices=(200, 250), default=250)
    try:
        run(parser.parse_args())
    except Exception as error:
        parser.exit(1, f'{type(error).__name__}: {error}\nInspect receipts and existing jobs; do not retry blindly.\n')


if __name__ == '__main__':
    main()
