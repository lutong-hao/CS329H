"""Check job chaining without submitting Slurm jobs or loading model weights."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

from distillation.integrity import digest


REPO = Path(__file__).resolve().parents[1]


class ComparisonLauncherTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        (self.root / 'cluster').mkdir()
        self.bin = self.root / 'bin'
        self.bin.mkdir()
        self.output = self.root / 'output'
        self.inputs = self.output / 'public5k64-inputs-256-min14-fp32'
        self.inputs.mkdir(parents=True)
        (self.inputs / 'geometry.complete').touch()
        for name in ('env.sh', 'public5k64_env.sh', 'public5k64_comparison.sh'):
            shutil.copy(REPO / 'cluster' / name, self.root / 'cluster' / name)
        (self.root / 'distillation').symlink_to(REPO / 'distillation', target_is_directory=True)
        (self.root / 'cluster/public5k64.sh').write_text(
            '#!/usr/bin/env bash\n'
            'printf "ot %s %s\\n" "$1" "$2" >> "$TEST_CALLS"\n'
            'if [[ "$1" == benchmark ]]; then\n'
            '  if [[ "$2" == pres1e-2 ]]; then echo "Benchmark: 101"; else echo "Benchmark: 102"; fi\n'
            'fi\n')
        (self.root / 'cluster/public5k64_dpo.sh').write_text(
            '#!/usr/bin/env bash\n'
            'printf "dpo %s\\n" "$1" >> "$TEST_CALLS"\n'
            '[[ "$1" != benchmark ]] || echo "DPO benchmark: 103"\n')
        fake = self.bin / 'sbatch'
        fake.write_text(f'#!{sys.executable}\n' +
            'import json, os, sys\n'
            'with open(os.environ["TEST_SUBMISSIONS"], "a") as f: f.write(json.dumps(sys.argv[1:])+"\\n")\n'
            'print("201")\n')
        fake.chmod(0o755)
        self.calls = self.root / 'calls.txt'
        self.submissions = self.root / 'submissions.jsonl'
        venv = self.root / '.venv/bin'
        venv.mkdir(parents=True)
        (venv / 'python').symlink_to(sys.executable)
        self.env = dict(os.environ, PICK_REPO_ROOT=str(self.root), PICK_PROJECT_ROOT=str(self.root),
            PICK_OUTPUT_ROOT=str(self.output), PICK_VENV=str(venv.parent),
            PICK_PUBLIC5K_MIN_TEACHER_IMAGES='14', PICK_PUBLIC5K_TEACHER_POLICY='student_resolution',
            PICK_PUBLIC5K_GPU_TYPE='h200nvl', PICK_ACCOUNT='test-account', PICK_PARTITION='test-partition',
            TEST_CALLS=str(self.calls), TEST_SUBMISSIONS=str(self.submissions),
            PATH=str(self.bin) + os.pathsep + os.environ['PATH'])
        for key in ('PICK_PUBLIC5K_TRAINING', 'PICK_PUBLIC5K_EVALUATIONS', 'PICK_PUBLIC5K_INPUTS',
                    'PICK_PUBLIC5K_DPO', 'PICK_PUBLIC5K_DPO_EVALUATIONS', 'PICK_DPO_BETA', 'PICK_DPO_LEARNING_RATE',
                    'PICK_PUBLIC_TRAIN_PROMPTS', 'PICK_PUBLIC_EVAL_PROMPTS', 'PICK_BENCHMARK_UPDATES', 'PICK_PUBLIC_IMAGES', 'PICK_PUBLIC5K_MATERIALIZED', 'PICK_PUBLIC5K_BANK'):
            self.env.pop(key, None)

    def run_action(self, action, **updates):
        return subprocess.run(['bash', 'cluster/public5k64_comparison.sh', action],
            cwd=self.root, env=dict(self.env, **updates), capture_output=True, text=True)

    def complete_benchmark(self, run, benchmark, step):
        (benchmark / 'trajectory-request.json').write_text(json.dumps({
            'source': str(self.inputs.resolve()), 'run': str(run.resolve()), 'every': None, 'steps': [step]}))
        (benchmark / 'trajectory.json').write_text(json.dumps({'status': 'complete', 'evaluations': [{
            'step': step, 'checkpoint': str(run.resolve() / f'checkpoint-{step:06d}') }]}))

    def test_benchmark_submits_only_three_short_runs_and_dependent_evaluations(self):
        result = self.run_action('benchmark')
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(self.calls.read_text().splitlines(), [
            'ot benchmark pres1e-2', 'ot benchmark pres5e-3', 'dpo benchmark'])
        submissions = [json.loads(line) for line in self.submissions.read_text().splitlines()]
        self.assertEqual(len(submissions), 3)
        for index, args in enumerate(submissions):
            self.assertIn(f'--dependency=afterok:{101+index}', args)
            self.assertIn('--kill-on-invalid-dep=yes', args)
            self.assertIn('--gres=gpu:h200nvl:1', args)
            self.assertIn(str(self.inputs), args)
            self.assertEqual(args[-1], 'diffusion_dpo' if index == 2 else 'ot')
            self.assertTrue(args[-2].endswith('-benchmark-evaluation'))
            self.assertEqual(args[-2], args[-3] + '-benchmark-evaluation')

    def test_missing_geometry_or_single_arm_override_prevents_submissions(self):
        for overrides in ({'PICK_PUBLIC5K_TRAINING': str(self.output / 'one-arm')}, {}):
            if not overrides:
                (self.inputs / 'geometry.complete').unlink()
            result = self.run_action('benchmark', **overrides)
            self.assertNotEqual(result.returncode, 0)
            self.assertFalse(self.calls.exists())
            self.assertFalse(self.submissions.exists())

    def test_full_training_requires_completed_evaluation_benchmarks(self):
        result = self.run_action('train5000')
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('Finish the three checkpoint-20', result.stderr)
        self.assertFalse(self.calls.exists())

    def test_plotting_is_cpu_batch_work(self):
        result = self.run_action('plot')
        self.assertEqual(result.returncode, 0, result.stderr)
        args = json.loads(self.submissions.read_text())
        self.assertIn('cluster/plot_comparison.sbatch', args)
        self.assertFalse(any(arg.startswith('--gres') for arg in args))
        self.assertIn(str(self.output / 'public5k64-pres1e-2-256-min14-checkpoints'), args)

    def test_full_evaluation_does_not_submit_partial_trajectories(self):
        result = self.run_action('evaluate')
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('Wait for all three full', result.stderr)
        self.assertFalse(self.calls.exists())
        self.assertFalse(self.submissions.exists())

    def reduced_profile(self, count=2000, eval_count=500):
        prefix = {1000: "public1k64", 2000: "public2k64"}[count]
        suffix = f"-dev{eval_count}" if eval_count != 500 else ""
        self.env['PICK_PUBLIC_TRAIN_PROMPTS'] = str(count)
        self.env['PICK_PUBLIC_EVAL_PROMPTS'] = str(eval_count)
        self.inputs = self.output / f'{prefix}-inputs-256-min14{suffix}-fp32'
        self.inputs.mkdir()
        (self.inputs / 'geometry.complete').touch()
        return [self.output / name for name in (
            f'{prefix}-pres1e-2-256-min14{suffix}-fp32', f'{prefix}-pres5e-3-256-min14{suffix}-fp32',
            f'{prefix}-dpo-cover-beta5000-lr1e-5-256-min14{suffix}-fp32')]

    def test_reduced_benchmarks_and_full_training_keep_all_three_arms_together(self):
        runs = self.reduced_profile()
        result = self.run_action('benchmark')
        self.assertEqual(result.returncode, 0, result.stderr)
        submissions = [json.loads(line) for line in self.submissions.read_text().splitlines()]
        for index, args in enumerate(submissions):
            self.assertEqual(args[-3], str(runs[index]))
            self.assertIn(str(self.inputs), args)
        self.calls.unlink()
        self.submissions.unlink()
        self.assertNotEqual(self.run_action('train5000').returncode, 0)
        self.assertNotEqual(self.run_action('train2000').returncode, 0)
        self.assertFalse(self.calls.exists())
        for run in runs:
            benchmark = run.with_name(run.name + '-benchmark-evaluation')
            benchmark.mkdir()
            self.complete_benchmark(run, benchmark, step=10 if self.env.get('PICK_PUBLIC_TRAIN_PROMPTS') == '1000' else 20)
        result = self.run_action('train2000')
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(self.calls.read_text().splitlines(), [
            'ot train pres1e-2', 'ot train pres5e-3', 'dpo train'])

    def test_reduced_full_evaluation_requires_verified_final_250_checkpoint(self):
        runs = self.reduced_profile()
        for run in runs:
            checkpoint = run / 'checkpoint-000250'
            checkpoint.mkdir(parents=True)
            (run / 'status.json').write_text(json.dumps({'status': 'complete'}))
            files = ('pytorch_lora_weights.safetensors', 'training-state.pt', 'config.json')
            for name in files:
                (checkpoint / name).write_bytes(b'test-only')
            (checkpoint / 'checkpoint-integrity.json').write_text(json.dumps({
                'step': 250, 'sha256': {name: digest(checkpoint / name) for name in files}}))
        result = self.run_action('evaluate')
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(self.calls.read_text().splitlines(), [
            'ot evaluate pres1e-2', 'ot evaluate pres5e-3', 'dpo evaluate'])
        self.calls.unlink()
        (runs[-1] / 'checkpoint-000250/training-state.pt').write_bytes(b'corrupt')
        self.assertNotEqual(self.run_action('evaluate').returncode, 0)
        self.assertFalse(self.calls.exists())

    def test_1000_profile_keeps_three_benchmarks_and_requires_final250_checkpoint(self):
        runs = self.reduced_profile(1000)
        result = self.run_action('benchmark')
        self.assertEqual(result.returncode, 0, result.stderr)
        submissions = [json.loads(line) for line in self.submissions.read_text().splitlines()]
        self.assertEqual(len(submissions), 3)
        self.assertEqual(result.stdout.count('Checkpoint-10 evaluation:'), 3)
        for index, args in enumerate(submissions):
            self.assertEqual(args[-3], str(runs[index]))
            self.assertIn(str(self.inputs), args)
            self.assertIn(f'--job-name=public1k64-eval10-{index}', args)
        self.calls.unlink()
        self.submissions.unlink()
        self.assertNotEqual(self.run_action('train2000').returncode, 0)
        self.assertFalse(self.calls.exists())
        for run in runs:
            benchmark = run.with_name(run.name + '-benchmark-evaluation')
            benchmark.mkdir()
            self.complete_benchmark(run, benchmark, step=10 if self.env.get('PICK_PUBLIC_TRAIN_PROMPTS') == '1000' else 20)
            checkpoint = run / 'checkpoint-000250'
            checkpoint.mkdir(parents=True)
            (run / 'status.json').write_text(json.dumps({'status': 'complete'}))
            files = ('pytorch_lora_weights.safetensors', 'training-state.pt', 'config.json')
            for name in files:
                (checkpoint / name).write_bytes(b'test-only')
            (checkpoint / 'checkpoint-integrity.json').write_text(json.dumps({
                'step': 250, 'sha256': {name: digest(checkpoint / name) for name in files}}))
        result = self.run_action('train1000')
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(self.calls.read_text().splitlines(), [
            'ot train pres1e-2', 'ot train pres5e-3', 'dpo train'])
        self.calls.unlink()
        result = self.run_action('evaluate')
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(self.calls.read_text().splitlines(), [
            'ot evaluate pres1e-2', 'ot evaluate pres5e-3', 'dpo evaluate'])

    def test_full_train_rejects_old_twenty_step_evaluations_under_ten_step_request(self):
        runs = self.reduced_profile(1000)
        for run in runs:
            benchmark = run.with_name(run.name + '-benchmark-evaluation')
            benchmark.mkdir()
            self.complete_benchmark(run, benchmark, 20)
        result = self.run_action('train1000')
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('exactly checkpoint 10', result.stderr)
        self.assertFalse(self.calls.exists())
        result = self.run_action('train1000', PICK_BENCHMARK_UPDATES='20')
        self.assertEqual(result.returncode, 0, result.stderr)


    def test_250_development_coordinator_keeps_all_three_new_paths_paired(self):
        runs = self.reduced_profile(1000, eval_count=250)
        result = self.run_action('benchmark')
        self.assertEqual(result.returncode, 0, result.stderr)
        submissions = [json.loads(line) for line in self.submissions.read_text().splitlines()]
        self.assertEqual(len(submissions), 3)
        for run, args in zip(runs, submissions):
            self.assertEqual(args[-3], str(run))
            self.assertIn('-dev250-fp32', args[-3])
            self.assertIn(str(self.inputs), args)
        self.submissions.unlink()
        result = self.run_action('plot')
        self.assertEqual(result.returncode, 0, result.stderr)
        args = json.loads(self.submissions.read_text())
        self.assertEqual(args[-1], str(self.output / 'public1k64-comparison-256-min14-dev250'))


    def test_200_development_coordinator_uses_three_isolated_matched_paths(self):
        runs = self.reduced_profile(1000, eval_count=200)
        result = self.run_action('benchmark')
        self.assertEqual(result.returncode, 0, result.stderr)
        submissions = [json.loads(line) for line in self.submissions.read_text().splitlines()]
        self.assertEqual(len(submissions), 3)
        self.assertEqual(result.stdout.count('Checkpoint-10 evaluation:'), 3)
        for run, args in zip(runs, submissions):
            self.assertEqual(args[-3], str(run))
            self.assertIn('-dev200-fp32', args[-3])
            self.assertIn(str(self.inputs), args)
        self.submissions.unlink()
        result = self.run_action('plot')
        self.assertEqual(result.returncode, 0, result.stderr)
        args = json.loads(self.submissions.read_text())
        self.assertEqual(args[-1], str(self.output / 'public1k64-comparison-256-min14-dev200'))


if __name__ == '__main__':
    unittest.main()
