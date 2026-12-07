"""Submission contracts for the public 10k workflow, with a recorded fake Slurm."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from distillation.config import Config


REPO = Path(__file__).resolve().parents[1]


class Public10kLauncherTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name).resolve()
        self.outputs = self.root / 'output'
        self.inputs = self.outputs / 'public10k-inputs-fp32'
        self.training = self.outputs / 'public10k-matching-g10-lr1e-5-fp32'
        self.controls = self.outputs / 'public10k-backprop-controls'
        self.log = self.root / 'submissions.jsonl'
        self.inputs.mkdir(parents=True)
        cfg = Config.load(REPO / 'distillation/configs/public10k-inputs-fp32.json')
        self.cfg = dict(cfg.to_dict(), output=str(self.inputs),
                        prompts=str(self.inputs / 'train-prompts.jsonl'))
        self.request = dict(train_pairs=10000, eval_pairs=500, eval_samples=4)
        self.write(self.inputs / 'resolved-config.json', self.cfg)
        self.write(self.inputs / 'request.json', self.request)
        (self.inputs / 'geometry.complete').touch()
        python = self.root / 'venv/bin/python'
        python.parent.mkdir(parents=True)
        python.symlink_to(sys.executable)
        binary = self.root / 'bin'
        binary.mkdir()
        sbatch = binary / 'sbatch'
        sbatch.write_text(f'''#!{sys.executable}
import json, os, sys
from pathlib import Path
path = Path(os.environ['TEST_SBATCH_LOG'])
records = path.read_text().splitlines() if path.exists() else []
number = len(records) + 1
with path.open('a') as stream:
    stream.write(json.dumps(dict(args=sys.argv[1:], environment={{key: value for key, value in os.environ.items() if key.startswith('PICK_')}})) + '\\n')
if os.environ.get('TEST_SBATCH_FAIL_CALL') == str(number):
    sys.exit('simulated scheduler submission failure')
print(str(1000 + number) + ';mock-cluster')
''')
        sbatch.chmod(0o755)
        self.env = {key: value for key, value in os.environ.items()
                    if not key.startswith('PICK_') and key not in ('BASH_ENV', 'ENV')}
        self.env.update(PATH=str(binary) + os.pathsep + self.env.get('PATH', ''),
                        PICK_ACCOUNT='test-account', PICK_PARTITION='test-gpu',
                        PICK_PROJECT_ROOT=str(self.root), PICK_OUTPUT_ROOT=str(self.outputs),
                        PICK_VENV=str(python.parent.parent), TEST_SBATCH_LOG=str(self.log))

    @staticmethod
    def write(path, value):
        path.write_text(json.dumps(value))

    def launch(self, action, method=None, **overrides):
        command = ['bash', str(REPO / 'cluster/public10k.sh'), action]
        if method is not None:
            command.append(method)
        env = dict(self.env, **overrides)
        return subprocess.run(command, cwd=REPO, env=env, capture_output=True, text=True)

    def submissions(self):
        return [json.loads(line) for line in self.log.read_text().splitlines()] if self.log.exists() else []

    def assert_success(self, result):
        self.assertEqual(result.returncode, 0, result.stderr)
        for record in self.submissions():
            self.assertIn('--parsable', record['args'])
            self.assertIn('--account=test-account', record['args'])
            self.assertIn('--partition=test-gpu', record['args'])
            self.assertIn('--export=ALL', record['args'])

    def variant(self, *, checkpoint=True, **changes):
        self.training.mkdir(parents=True, exist_ok=True)
        cfg = dict(self.cfg, output=str(self.training),
                   prompts=str(self.training / 'train-prompts.jsonl'), **changes)
        self.write(self.training / 'resolved-config.json', cfg)
        self.write(self.training / 'training-variant.json', dict(source=str(self.inputs)))
        if checkpoint:
            (self.training / 'latest-checkpoint.txt').write_text('checkpoint-000020\n')

    def test_prepare_submits_only_data_and_dependent_geometry_and_resets_stale_profile(self):
        result = self.launch('prepare', PICK_SOURCE='generated', PICK_CONFIG='old.json', PICK_RUN_NAME='old-run')
        self.assert_success(result)
        data, geometry = self.submissions()
        self.assertEqual(data['args'][-2:], ['cluster/prepare.sbatch', 'public10k-inputs'])
        self.assertEqual(geometry['args'][-2:], ['cluster/gpu.sbatch', 'geometry10k-inputs'])
        self.assertIn('--dependency=afterok:1001', geometry['args'])
        self.assertIn('--kill-on-invalid-dep=yes', geometry['args'])
        for record in (data, geometry):
            self.assertEqual(record['environment']['PICK_SOURCE'], 'comparisons')
            self.assertEqual(record['environment']['PICK_RUN_NAME'], 'public10k-inputs-fp32')
            self.assertEqual(record['environment']['PICK_CONFIG'], str(REPO / 'distillation/configs/public10k-inputs-fp32.json'))
            self.assertFalse(any('variant.sbatch' in arg or 'controlled.sbatch' in arg for arg in record['args']))
        self.assertIn('Data: 1001', result.stdout)
        self.assertIn('Geometry: 1002', result.stdout)

    def test_failed_data_submission_does_not_submit_geometry(self):
        result = self.launch('prepare', TEST_SBATCH_FAIL_CALL='1')
        self.assertNotEqual(result.returncode, 0)
        self.assertEqual(len(self.submissions()), 1)
        self.assertIn('simulated scheduler submission failure', result.stderr)

    def test_inspect_reads_saved_settings_without_slurm_account_or_submission(self):
        self.write(self.inputs / 'status.json', dict(status='ready_for_training'))
        result = self.launch('inspect', PICK_ACCOUNT='', PICK_PARTITION='')
        self.assertEqual(result.returncode, 0, result.stderr)
        report, end = json.JSONDecoder().raw_decode(result.stdout)
        self.assertEqual(report['output'], str(self.inputs))
        self.assertEqual(report['status']['status'], 'ready_for_training')
        self.assertEqual(report['settings']['gradient_steps'], 10)
        self.assertEqual(result.stdout[end:].strip(), f'Not available yet: {self.training}/status.json')
        self.assertEqual(self.submissions(), [])

    def test_controls_submit_two_sequential_arrays_with_identical_settings_except_cutoff(self):
        result = self.launch('controls', PICK_DIAGNOSTIC_INITIAL_STATE='/stale/state.pt',
                             PICK_DIAGNOSTIC_LEARNING_RATE='7', PICK_DIAGNOSTIC_UPDATES='100')
        self.assert_success(result)
        eight, ten = self.submissions()
        for steps, record in ((8, eight), (10, ten)):
            self.assertIn('--array=1-3%1', record['args'])
            self.assertEqual(record['args'][-3:], ['cluster/controlled.sbatch', str(self.inputs), str(self.controls / f'grad{steps}')])
            env = record['environment']
            self.assertEqual(env['PICK_DIAGNOSTIC_GRADIENT_STEPS'], str(steps))
            self.assertEqual(env['PICK_DIAGNOSTIC_PRECISION'], 'fp32')
            self.assertEqual(env['PICK_DIAGNOSTIC_STRICT_NUMERICS'], '1')
            self.assertEqual(env['PICK_DIAGNOSTIC_LEARNING_RATE'], '1e-5')
            self.assertEqual(env['PICK_DIAGNOSTIC_MAX_GRAD_NORM'], '1')
            self.assertEqual(env['PICK_DIAGNOSTIC_UPDATES'], '20')
            self.assertEqual(env['PICK_DIAGNOSTIC_STUDENT_SAMPLES'], '4')
            self.assertEqual(env['PICK_DIAGNOSTIC_TEACHER_SAMPLES'], '2')
            self.assertEqual(env['PICK_DIAGNOSTIC_CHECK_FROZEN_UPDATE'], '1')
            self.assertEqual(env['PICK_DIAGNOSTIC_UPDATE_SCALES'], '1 0.5 0.25 0.1')
            self.assertNotIn('PICK_DIAGNOSTIC_INITIAL_STATE', env)
        self.assertFalse(any(arg.startswith('--dependency=') for arg in eight['args']))
        self.assertIn('--dependency=afterok:1001', ten['args'])
        self.assertIn('--kill-on-invalid-dep=yes', ten['args'])

    def test_controls_do_not_depend_on_an_unrelated_training_variant_configuration(self):
        self.variant(preservation_weight=.001, gradient_steps=8)
        self.assert_success(self.launch('controls'))
        self.assertEqual(len(self.submissions()), 2)

    def test_new_benchmark_prepares_full_budget_then_submits_absolute_twenty_update_cap(self):
        before = (self.inputs / 'resolved-config.json').read_bytes()
        result = self.launch('benchmark')
        self.assert_success(result)
        prepare, benchmark = self.submissions()
        self.assertEqual(prepare['args'][-5:], ['cluster/variant_prepare.sbatch', str(self.inputs), str(self.training), '0', '1250'])
        self.assertEqual(benchmark['args'][-3:], ['cluster/variant.sbatch', str(self.training), '20'])
        self.assertIn('--dependency=afterok:1001', benchmark['args'])
        self.assertIn('--kill-on-invalid-dep=yes', benchmark['args'])
        env = prepare['environment']
        self.assertEqual(env['PICK_TRAIN_GRADIENT_STEPS'], '10')
        self.assertEqual(env['PICK_TRAIN_LEARNING_RATE'], '1e-5')
        self.assertEqual(env['PICK_TRAIN_STUDENT_BATCH'], '4')
        self.assertEqual(env['PICK_TRAIN_ACCUMULATION_STEPS'], '8')
        self.assertEqual((self.inputs / 'resolved-config.json').read_bytes(), before)

    def test_preservation_variant_uses_distinct_output_and_weight(self):
        result = self.launch('benchmark', 'pres1e-3')
        self.assert_success(result)
        prepare, benchmark = self.submissions()
        expected = str(self.outputs / 'public10k-pres1e-3-g10-lr1e-5-fp32')
        self.assertEqual(prepare['args'][-3:], [expected, '0.001', '1250'])
        self.assertEqual(benchmark['args'][-2:], [expected, '20'])

    def test_existing_benchmark_reuses_variant_and_full_train_has_no_cap(self):
        self.variant()
        self.assert_success(self.launch('benchmark'))
        record, = self.submissions()
        self.assertEqual(record['args'][-3:], ['cluster/variant.sbatch', str(self.training), '20'])
        self.assertFalse(any(arg.startswith('--dependency=') for arg in record['args']))
        self.log.unlink()
        self.assert_success(self.launch('train', PICK_TRAIN_WALLTIME='2-00:00:00'))
        record, = self.submissions()
        self.assertEqual(record['args'][-2:], ['cluster/variant.sbatch', str(self.training)])
        self.assertIn('--time=2-00:00:00', record['args'])
        self.assertNotIn('--stop-after-updates', record['args'])

    def test_invalid_source_budget_or_sampling_settings_fail_before_submission(self):
        cases = [('request.json', dict(self.request, train_pairs=500)),
                 ('request.json', dict(self.request, eval_samples=2)),
                 ('resolved-config.json', dict(self.cfg, strict_numerics=False)),
                 ('resolved-config.json', dict(self.cfg, student_resolution=512)),
                 ('resolved-config.json', dict(self.cfg, prompt_sampling='with_replacement'))]
        for name, value in cases:
            path = self.inputs / name
            original = path.read_bytes()
            try:
                self.write(path, value)
                with self.subTest(name=name, value=value):
                    result = self.launch('benchmark')
                    self.assertNotEqual(result.returncode, 0)
                    self.assertEqual(self.submissions(), [])
            finally:
                path.write_bytes(original)

    def test_mismatched_existing_variant_or_missing_benchmark_fail_before_submission(self):
        for changes in (dict(preservation_weight=.001), dict(gradient_steps=8), dict(learning_rate=1e-6)):
            with self.subTest(changes=changes):
                self.variant(**changes)
                result = self.launch('train')
                self.assertNotEqual(result.returncode, 0)
                self.assertIn('Existing training settings differ', result.stderr)
                self.assertEqual(self.submissions(), [])
        self.variant()
        self.write(self.training / 'training-variant.json', dict(source=str(self.root / 'other-inputs')))
        result = self.launch('benchmark')
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('different input bundle', result.stderr)
        self.assertEqual(self.submissions(), [])
        self.variant(checkpoint=False)
        (self.training / 'latest-checkpoint.txt').unlink()
        result = self.launch('train')
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('Finish the 20-update benchmark', result.stderr)
        self.assertEqual(self.submissions(), [])

    def test_relative_training_output_and_missing_account_fail_before_submission(self):
        for overrides in (dict(PICK_PUBLIC10K_TRAINING='relative/run'), dict(PICK_ACCOUNT='')):
            with self.subTest(overrides=overrides):
                result = self.launch('benchmark', **overrides)
                self.assertNotEqual(result.returncode, 0)
                self.assertEqual(self.submissions(), [])

    def test_invalid_training_override_fails_before_allocating_variant_jobs(self):
        for overrides in (dict(PICK_TRAIN_LEARNING_RATE='nan'), dict(PICK_TRAIN_LEARNING_RATE='0'),
                          dict(PICK_TRAIN_GRADIENT_STEPS='11'), dict(PICK_TRAIN_GRADIENT_STEPS='1.5')):
            with self.subTest(overrides=overrides):
                result = self.launch('benchmark', **overrides)
                self.assertNotEqual(result.returncode, 0)
                self.assertEqual(self.submissions(), [])

    def test_variant_gpu_script_routes_capped_and_uncapped_commands(self):
        # The scheduler recorder checks submission dependencies; separately
        # exercise the submitted GPU entrypoint without loading any models.
        python = self.root / 'argument-venv/bin/python'
        python.parent.mkdir(parents=True)
        python.write_text('#!/usr/bin/env bash\nprintf \'%s\\0\' "$@"\n')
        python.chmod(0o755)
        env = dict(self.env, PICK_VENV=str(python.parent.parent), SLURM_SUBMIT_DIR=str(REPO))
        for cap in (None, '20'):
            with self.subTest(cap=cap):
                command = ['bash', str(REPO / 'cluster/variant.sbatch'), str(self.training)]
                if cap is not None:
                    command.append(cap)
                result = subprocess.run(command, cwd=REPO, env=env, capture_output=True, text=True)
                self.assertEqual(result.returncode, 0, result.stderr)
                args = result.stdout.rstrip('\0').split('\0')
                self.assertEqual(args[:2], ['-u', 'cluster/time_command.py'])
                self.assertEqual(args[args.index('--phase')+1], 'benchmark' if cap else 'train')
                self.assertEqual(args[args.index('--scope')+1],
                                 'training' if cap else 'training_and_final_evaluation')
                self.assertEqual(args[args.index('--run')+1], str(self.training))
                self.assertEqual(Path(args[args.index('--receipt')+1]).parent,
                                 self.root / 'output/experiment-timings' / self.training.name)
                child = args[args.index('--')+1:]
                self.assertEqual(child[0], str(python))
                expected = ['-u', 'cluster/fork_training.py', 'run', str(self.training)]
                if cap is not None:
                    expected.extend(['--stop-after-updates', cap])
                self.assertEqual(child[1:], expected)
                self.assertEqual(self.submissions(), [])


if __name__ == '__main__':
    unittest.main()
