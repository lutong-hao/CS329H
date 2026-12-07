"""Grouped DPO submission contracts, exercised without Slurm or a GPU."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from distillation.config import Config, fingerprint
from distillation.integrity import digest


REPO = Path(__file__).resolve().parents[1]


class Public5k64DPOLauncherTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name).resolve()
        self.inputs = self.root / 'output/public5k64-inputs-256-fp32'
        self.output = self.root / 'output/public5k64-dpo-cover-beta5000-lr1e-5-256-fp32'
        self.evaluations = self.output.with_name(self.output.name + '-checkpoints')
        self.inputs.mkdir(parents=True)
        self.cfg = Config.load(REPO / 'distillation/configs/public5k64-inputs-fp32.json').to_dict()
        self.cfg['teacher_image_policy'] = 'student_resolution'
        self.write(self.inputs / 'resolved-config.json', self.cfg)
        self.write(self.inputs / 'request.json', dict(train_pairs=5000, eval_pairs=500, eval_samples=4))
        (self.inputs / 'geometry.complete').touch()
        python = self.root / 'venv/bin/python'
        python.parent.mkdir(parents=True)
        python.symlink_to(sys.executable)
        binary = self.root / 'bin'
        binary.mkdir()
        self.log = self.root / 'submissions.jsonl'
        scheduler = binary / 'sbatch'
        scheduler.write_text(f'''#!{sys.executable}
import json, os, sys
from pathlib import Path
with Path(os.environ['TEST_SBATCH_LOG']).open('a') as stream:
    stream.write(json.dumps(sys.argv[1:]) + '\\n')
if os.environ.get('TEST_SBATCH_FAIL'):
    sys.exit('simulated submission failure')
print(os.environ.get('TEST_SBATCH_RESULT', '12345;cluster'))
''')
        scheduler.chmod(0o755)
        self.env = {key: value for key, value in os.environ.items()
                    if not key.startswith('PICK_') and key not in ('BASH_ENV', 'ENV')}
        self.env.update(PATH=str(binary) + os.pathsep + self.env.get('PATH', ''),
                        PICK_PROJECT_ROOT=str(self.root), PICK_OUTPUT_ROOT=str(self.root / 'output'),
                        PICK_VENV=str(python.parent.parent), PICK_ACCOUNT='account', PICK_PARTITION='partition',
                        TEST_SBATCH_LOG=str(self.log))

    @staticmethod
    def write(path, record):
        path.write_text(json.dumps(record))

    def launch(self, action, **env):
        return subprocess.run(['bash', str(REPO / 'cluster/public5k64_dpo.sh'), action], cwd=REPO,
                              env=dict(self.env, **env), capture_output=True, text=True)

    def submissions(self):
        return [json.loads(line) for line in self.log.read_text().splitlines()] if self.log.exists() else []

    def prepared(self, step=None, **changes):
        self.output.mkdir(parents=True, exist_ok=True)
        record = dict(schema_version=3, pairing_policy='bank_cover', source_run=str(self.inputs),
                      preference_source='pickscore', beta=5000.0, train_prompts=5000, heldout_prompts=500,
                      eligible_pairs=74933, tied_pairs=0, unique_training_images=148993,
                      config=dict(self.cfg, output=str(self.output), learning_rate=1e-5,
                                  updates=625, accumulation_steps=8, checkpoint_every=200))
        record.update(changes)
        self.write(self.output / 'dpo-config.json', record)
        if step is not None:
            directory = self.output / f'checkpoint-{step:06d}'
            directory.mkdir(exist_ok=True)
            self.write(directory / 'config.json', record['config'])
            (directory / 'training-state.pt').write_bytes(b'test-only state')
            (directory / 'pytorch_lora_weights.safetensors').write_bytes(b'test-only adapter')
            self.write(directory / 'checkpoint-integrity.json', dict(step=step, sha256={
                name: digest(directory / name) for name in (
                    'config.json', 'training-state.pt', 'pytorch_lora_weights.safetensors')}))
            self.write(directory / 'dpo-checkpoint.json', dict(step=step,
                training_fingerprint=fingerprint(record),
                adapter_sha256=digest(directory / 'pytorch_lora_weights.safetensors'),
                training_state_sha256=digest(directory / 'training-state.pt')))
            (self.output / 'latest-checkpoint.txt').write_text(str(directory) + '\n')
        return record

    def test_benchmark_submits_one_gpu_with_explicit_account_and_named_256_output(self):
        result = self.launch('benchmark')
        self.assertEqual(result.returncode, 0, result.stderr)
        submission, = self.submissions()
        for flag in ('--account=account', '--partition=partition', '--time=08:00:00', '--export=ALL',
                     '--gres=gpu:1'):
            self.assertIn(flag, submission)
        self.assertEqual(submission[-7:], ['cluster/dpo_public5k64.sbatch', str(self.inputs), str(self.output),
                                          'benchmark', '5000', '1e-5', str(self.evaluations)])
        self.assertIn('12345', result.stdout)
        self.assertFalse(self.output.exists())

    def test_selected_gpu_type_applies_to_benchmark_training_and_evaluation(self):
        for action in ('benchmark', 'train', 'evaluate'):
            with self.subTest(action=action):
                if self.log.exists():
                    self.log.unlink()
                if action != 'benchmark':
                    self.prepared(step=200 if action == 'evaluate' else 20)
                result = self.launch(action, PICK_PUBLIC5K_GPU_TYPE='h200nvl')
                self.assertEqual(result.returncode, 0, result.stderr)
                submission, = self.submissions()
                self.assertEqual([arg for arg in submission if arg.startswith('--gres')],
                                 ['--gres=gpu:h200nvl:1'])

    def test_invalid_gpu_type_never_submits(self):
        for gpu_type in ('gpu:h200nvl:1', 'h200nvl:2', 'h200 nvl', '--gres=gpu:2', 'h200nvl\n'):
            with self.subTest(gpu_type=gpu_type):
                result = self.launch('benchmark', PICK_PUBLIC5K_GPU_TYPE=gpu_type)
                self.assertNotEqual(result.returncode, 0)
                self.assertIn('PICK_PUBLIC5K_GPU_TYPE', result.stderr)
                self.assertEqual(self.submissions(), [])

    def test_native_policy_requires_explicit_opt_in_and_uses_separate_output(self):
        native = self.inputs.with_name('public5k64-inputs-fp32')
        native.mkdir()
        self.write(native / 'resolved-config.json', dict(self.cfg, teacher_image_policy='native'))
        self.write(native / 'request.json', dict(train_pairs=5000, eval_pairs=500, eval_samples=4))
        (native / 'geometry.complete').touch()
        result = self.launch('benchmark', PICK_PUBLIC5K_TEACHER_POLICY='native')
        self.assertEqual(result.returncode, 0, result.stderr)
        submission, = self.submissions()
        self.assertEqual(submission[-6], str(native))
        self.assertEqual(Path(submission[-5]).name, 'public5k64-dpo-cover-beta5000-lr1e-5-fp32')

    def test_min14_profile_requires_min14_source_and_uses_separate_output(self):
        result = self.launch('benchmark', PICK_PUBLIC5K_MIN_TEACHER_IMAGES='14',
                             PICK_PUBLIC5K_INPUTS=str(self.inputs))
        self.assertNotEqual(result.returncode, 0)
        self.assertEqual(self.submissions(), [])
        recovered = self.inputs.with_name('public5k64-inputs-256-min14-fp32')
        recovered.mkdir()
        self.write(recovered / 'resolved-config.json', dict(self.cfg, min_teacher_samples=14))
        self.write(recovered / 'request.json', dict(train_pairs=5000, eval_pairs=500, eval_samples=4))
        (recovered / 'geometry.complete').touch()
        result = self.launch('benchmark', PICK_PUBLIC5K_MIN_TEACHER_IMAGES='14')
        self.assertEqual(result.returncode, 0, result.stderr)
        submission, = self.submissions()
        self.assertEqual(submission[-6], str(recovered))
        self.assertEqual(Path(submission[-5]).name, 'public5k64-dpo-cover-beta5000-lr1e-5-256-min14-fp32')
        self.log.unlink()
        result = self.launch('benchmark', PICK_PUBLIC5K_INPUTS=str(recovered))
        self.assertNotEqual(result.returncode, 0)
        self.assertEqual(self.submissions(), [])

    def test_invalid_minimum_and_mismatched_prepared_minimum_never_submit(self):
        for minimum in ('13', '15', '14.0', '14 '):
            self.assertNotEqual(self.launch('benchmark', PICK_PUBLIC5K_MIN_TEACHER_IMAGES=minimum).returncode, 0)
            self.assertEqual(self.submissions(), [])
        self.prepared(config=dict(self.cfg, min_teacher_samples=14))
        self.assertNotEqual(self.launch('benchmark').returncode, 0)
        self.assertEqual(self.submissions(), [])

    def test_missing_or_short_benchmark_prevents_full_training(self):
        for step in (None, 10):
            self.prepared(step=step)
            self.assertNotEqual(self.launch('train').returncode, 0)
            self.assertEqual(self.submissions(), [])
        self.prepared(step=20)
        result = self.launch('train')
        self.assertEqual(result.returncode, 0, result.stderr)
        submission, = self.submissions()
        self.assertIn('--time=3-00:00:00', submission)
        self.assertEqual(submission[-4], 'train')
        self.log.unlink()
        (self.output / 'checkpoint-000020/training-state.pt').write_bytes(b'corrupt')
        self.assertNotEqual(self.launch('train').returncode, 0)
        self.assertEqual(self.submissions(), [])

    def test_evaluation_requires_a_cadence_checkpoint(self):
        self.prepared(step=20)
        self.assertNotEqual(self.launch('evaluate').returncode, 0)
        self.assertEqual(self.submissions(), [])
        self.prepared(step=200)
        result = self.launch('evaluate')
        self.assertEqual(result.returncode, 0, result.stderr)
        submission, = self.submissions()
        self.assertIn('--time=24:00:00', submission)
        self.assertEqual(submission[-4], 'evaluate')

    def test_reject_old_two_image_inputs_and_mismatched_numerical_protocol(self):
        for change in (dict(variable_teacher_samples=False), dict(teacher_samples=2),
                       dict(geometry_anchors='balanced'), dict(student_resolution=512),
                       dict(precision='fp16'), dict(strict_numerics=False),
                       dict(teacher_image_policy='native')):
            with self.subTest(change=change):
                self.write(self.inputs / 'resolved-config.json', dict(self.cfg, **change))
                self.assertNotEqual(self.launch('benchmark').returncode, 0)
                self.assertEqual(self.submissions(), [])

    def test_changed_prepared_pairing_labels_or_budget_are_rejected(self):
        for change in (dict(schema_version=2), dict(pairing_policy='original_pairs'),
                       dict(preference_source='human'), dict(beta=100),
                       dict(config=dict(self.cfg, accumulation_steps=1)),
                       dict(config=dict(self.cfg, checkpoint_every=50))):
            with self.subTest(change=change):
                self.prepared(**change)
                self.assertNotEqual(self.launch('benchmark').returncode, 0)
                self.assertEqual(self.submissions(), [])

    def test_invalid_paths_hyperparameters_and_missing_account_never_submit(self):
        for env in (dict(PICK_DPO_BETA='nan'), dict(PICK_DPO_LEARNING_RATE='-1'),
                    dict(PICK_PUBLIC5K_DPO=str(self.inputs / 'dpo')), dict(PICK_ACCOUNT=''),
                    dict(PICK_PARTITION=''), dict(PICK_PUBLIC5K_DPO='relative')):
            with self.subTest(env=env):
                self.assertNotEqual(self.launch('benchmark', **env).returncode, 0)
                self.assertEqual(self.submissions(), [])

    def test_scheduler_failure_and_invalid_id_are_not_reported_as_success(self):
        for env in (dict(TEST_SBATCH_FAIL='1'), dict(TEST_SBATCH_RESULT='not-a-job')):
            with self.subTest(env=env):
                result = self.launch('benchmark', **env)
                self.assertNotEqual(result.returncode, 0)
                self.assertNotIn('DPO benchmark:', result.stdout)

    def test_inspect_requires_no_scheduler_account(self):
        result = self.launch('inspect', PICK_ACCOUNT='', PICK_PARTITION='')
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn('Not available yet:', result.stdout)
        self.assertEqual(self.submissions(), [])

    def entrypoint(self, action, *, execute_validation=False, expect_success=True, **overrides):
        python = self.root / 'recorder/bin/python'
        python.parent.mkdir(parents=True, exist_ok=True)
        calls = self.root / 'python-calls.jsonl'
        timing_calls = self.root / 'timing-calls.jsonl'
        if calls.exists():
            calls.unlink()
        if timing_calls.exists():
            timing_calls.unlink()
        python.write_text(f'''#!{sys.executable}
import json, os, subprocess, sys
from pathlib import Path
if 'cluster/time_command.py' in sys.argv:
    with Path(os.environ['TEST_TIMING_LOG']).open('a') as stream:
        stream.write(json.dumps(sys.argv[1:]) + '\\n')
    raise SystemExit(subprocess.run(sys.argv[sys.argv.index('--')+1:], check=False).returncode)
with Path(os.environ['TEST_PYTHON_LOG']).open('a') as stream:
    stream.write(json.dumps(dict(args=sys.argv[1:], offline=os.environ.get('HF_HUB_OFFLINE'))) + '\\n')
if '-' in sys.argv[1:]:
    code = sys.stdin.read()
    if os.environ.get('TEST_EXECUTE_VALIDATION') == '1':
        sys.argv = sys.argv[1:]
        exec(compile(code, '<batch-validation>', 'exec'), {{'__name__': '__main__'}})
''')
        python.chmod(0o755)
        result = subprocess.run(['bash', 'cluster/dpo_public5k64.sbatch', str(self.inputs),
                                 str(self.output), action, '5000', '1e-5', str(self.evaluations)], cwd=REPO,
                                env=dict(self.env, PICK_VENV=str(python.parent.parent),
                                         TEST_PYTHON_LOG=str(calls), SLURM_SUBMIT_DIR=str(REPO),
                                         TEST_TIMING_LOG=str(timing_calls),
                                         TEST_EXECUTE_VALIDATION='1' if execute_validation else '0',
                                         **overrides),
                                capture_output=True, text=True)
        if expect_success:
            self.assertEqual(result.returncode, 0, result.stderr)
        else:
            self.assertNotEqual(result.returncode, 0)
            self.assertIn('Incomplete grouped DPO coverage', result.stderr)
        self.timing_calls = ([json.loads(line) for line in timing_calls.read_text().splitlines()]
                             if timing_calls.exists() else [])
        return [json.loads(line) for line in calls.read_text().splitlines()]

    def test_batch_benchmark_runs_full_budget_grouped_preparation_then_twenty_update_cap(self):
        prepare, validate, train = self.entrypoint('benchmark')
        args = prepare['args']
        self.assertEqual(args[:4], ['-u', '-m', 'distillation.dpo', 'prepare'])
        for flag, value in (('--updates', '625'), ('--accumulation-steps', '8'),
                            ('--preference-source', 'pickscore'), ('--checkpoint-every', '200'),
                            ('--pairing-policy', 'bank_cover'), ('--beta', '5000'),
                            ('--learning-rate', '1e-5')):
            self.assertEqual(args[args.index(flag)+1], value)
        self.assertIn('--resume', args)
        self.assertEqual(train['args'], ['-u', '-m', 'distillation.dpo', 'train', '--output', str(self.output),
                                         '--resume', '--stop-after-updates', '20'])
        self.assertTrue(all(call['offline'] == '1' for call in (prepare, validate, train)))
        timing, = self.timing_calls
        self.assertEqual(timing[timing.index('--phase')+1], 'benchmark')
        self.assertEqual(timing[timing.index('--scope')+1], 'preparation_and_training')
        self.assertEqual(timing[timing.index('--run')+1], str(self.output))
        self.assertEqual(timing[timing.index('--')+1:], ['bash', str(REPO / 'cluster/dpo_public5k64.sbatch'),
            '--timing-child', str(self.inputs), str(self.output), 'benchmark', '5000', '1e-5', str(self.evaluations)])

    def test_batch_coverage_minimum_follows_selected_profile(self):
        for minimum in (14, 16):
            for image_count, accepted in ((5000*minimum, True), (5000*minimum-1, False)):
                with self.subTest(minimum=minimum, image_count=image_count):
                    self.prepared(unique_training_images=image_count,
                                  config=dict(self.cfg, min_teacher_samples=minimum))
                    records = self.entrypoint('benchmark', execute_validation=True,
                                             expect_success=accepted,
                                             PICK_PUBLIC5K_MIN_TEACHER_IMAGES=str(minimum))
                    self.assertEqual(len(records), 3 if accepted else 2)
        self.prepared(config=dict(self.cfg, min_teacher_samples=16))
        records = self.entrypoint('benchmark', execute_validation=True, expect_success=False,
                                  PICK_PUBLIC5K_MIN_TEACHER_IMAGES='14')
        self.assertEqual(len(records), 2)

    def test_batch_evaluation_uses_shared_200_step_trajectory_path(self):
        record, = self.entrypoint('evaluate')
        self.assertEqual(record['args'], ['-u', '-m', 'distillation.evaluate_checkpoints',
            '--source', str(self.inputs), '--run', str(self.output), '--output', str(self.evaluations),
            '--every', '200', '--retry-incomplete'])
        self.assertEqual(record['offline'], '1')

    def reduced_profile(self, count=2000, eval_count=500):
        prefix = {1000: "public1k64", 2000: "public2k64"}[count]
        suffix = f"-dev{eval_count}" if eval_count != 500 else ""
        self.inputs = self.inputs.with_name(f'{prefix}-inputs-256-min14{suffix}-fp32')
        self.output = self.output.with_name(f'{prefix}-dpo-cover-beta5000-lr1e-5-256-min14{suffix}-fp32')
        self.evaluations = self.output.with_name(self.output.name + '-checkpoints')
        self.inputs.mkdir()
        self.cfg = dict(self.cfg, updates=250, accumulation_steps=4 if count == 1000 else 8, min_teacher_samples=14)
        self.write(self.inputs / 'resolved-config.json', self.cfg)
        self.write(self.inputs / 'request.json', dict(train_pairs=count, eval_pairs=eval_count, eval_samples=4))
        (self.inputs / 'geometry.complete').touch()
        self.env.update(PICK_PUBLIC_TRAIN_PROMPTS=str(count), PICK_PUBLIC5K_MIN_TEACHER_IMAGES='14', PICK_PUBLIC_EVAL_PROMPTS=str(eval_count))

    def test_reduced_dpo_uses_same_prompt_budget_and_keeps_coverage_pairing(self):
        self.reduced_profile()
        result = self.launch('benchmark')
        self.assertEqual(result.returncode, 0, result.stderr)
        submission, = self.submissions()
        self.assertIn(str(self.inputs), submission)
        self.assertIn(str(self.output), submission)
        self.assertIn('2,000 prompts', result.stdout)
        prepare, validate, train = self.entrypoint('benchmark')
        args = prepare['args']
        self.assertEqual(args[args.index('--updates')+1], '250')
        self.assertEqual(args[args.index('--pairing-policy')+1], 'bank_cover')
        self.assertEqual(args[args.index('--accumulation-steps')+1], '8')
        self.assertEqual(args[args.index('--checkpoint-every')+1], '200')
        self.assertEqual(train['args'][-2:], ['--stop-after-updates', '20'])
        self.log.unlink()
        self.prepared(step=20, train_prompts=2000, config=self.cfg)
        self.assertEqual(self.launch('train').returncode, 0)
        self.log.unlink()
        self.prepared(step=251, train_prompts=2000, config=self.cfg)
        self.assertNotEqual(self.launch('train').returncode, 0)
        self.assertEqual(self.submissions(), [])

    def test_reduced_dpo_checks_real_prompt_count_and_complete_image_coverage(self):
        self.reduced_profile()
        for image_count, accepted in ((28000, True), (27999, False)):
            self.prepared(train_prompts=2000, unique_training_images=image_count, config=self.cfg)
            records = self.entrypoint('benchmark', execute_validation=True, expect_success=accepted)
            self.assertEqual(len(records), 3 if accepted else 2)
        self.prepared(train_prompts=5000, config=self.cfg)
        self.assertNotEqual(self.launch('benchmark').returncode, 0)
        self.assertEqual(self.submissions(), [])
        self.write(self.inputs / 'request.json', dict(train_pairs=5000, eval_pairs=500, eval_samples=4))
        self.assertNotEqual(self.launch('benchmark').returncode, 0)
        self.assertEqual(self.submissions(), [])

    def test_1000_dpo_prepares_four_prompt_updates_and_accepts_final250_evaluation(self):
        self.reduced_profile(1000)
        prepare, _, train = self.entrypoint('benchmark')
        args = prepare['args']
        self.assertEqual(args[args.index('--updates')+1], '250')
        self.assertEqual(args[args.index('--accumulation-steps')+1], '4')
        self.assertEqual(train['args'][-2:], ['--stop-after-updates', '10'])
        self.prepared(step=10, train_prompts=1000, config=self.cfg)
        self.assertNotEqual(self.launch('evaluate').returncode, 0)
        self.prepared(step=250, train_prompts=1000, config=self.cfg)
        result = self.launch('evaluate')
        self.assertEqual(result.returncode, 0, result.stderr)
        submission, = self.submissions()
        self.assertEqual(submission[-4], 'evaluate')


    def test_ten_step_dpo_checkpoint_allows_resume_and_twenty_override_remains_available(self):
        self.reduced_profile(1000)
        self.prepared(step=9, train_prompts=1000, config=self.cfg)
        self.assertNotEqual(self.launch('train').returncode, 0)
        self.prepared(step=10, train_prompts=1000, config=self.cfg)
        result = self.launch('train')
        self.assertEqual(result.returncode, 0, result.stderr)
        self.log.unlink()
        self.assertNotEqual(self.launch('train', PICK_BENCHMARK_UPDATES='20').returncode, 0)
        self.assertEqual(self.submissions(), [])
        _, _, train = self.entrypoint('benchmark', PICK_BENCHMARK_UPDATES='20')
        self.assertEqual(train['args'][-2:], ['--stop-after-updates', '20'])


    def test_250_development_dpo_matches_source_and_prepared_quotas(self):
        self.reduced_profile(1000, eval_count=250)
        result = self.launch('benchmark')
        self.assertEqual(result.returncode, 0, result.stderr)
        submission, = self.submissions()
        self.assertIn(str(self.inputs), submission)
        self.assertIn(str(self.output), submission)
        self.assertIn('-dev250-fp32', str(self.output))
        self.log.unlink()
        self.prepared(step=10, train_prompts=1000, heldout_prompts=250, config=self.cfg)
        records = self.entrypoint('benchmark', execute_validation=True)
        self.assertEqual(records[-1]['args'][-2:], ['--stop-after-updates', '10'])
        self.assertEqual(self.launch('train').returncode, 0)
        self.log.unlink()
        self.prepared(train_prompts=1000, heldout_prompts=500, config=self.cfg)
        self.assertNotEqual(self.launch('benchmark').returncode, 0)
        self.entrypoint('benchmark', execute_validation=True, expect_success=False)
        self.assertEqual(self.submissions(), [])
        self.write(self.inputs / 'request.json', dict(train_pairs=1000, eval_pairs=500, eval_samples=4))
        self.assertNotEqual(self.launch('benchmark').returncode, 0)
        self.assertEqual(self.submissions(), [])


    def test_200_development_dpo_rejects250_quota_and_matches_new_paths(self):
        self.reduced_profile(1000, eval_count=200)
        result = self.launch('benchmark')
        self.assertEqual(result.returncode, 0, result.stderr)
        submission, = self.submissions()
        self.assertIn(str(self.output), submission)
        self.assertIn('-dev200-fp32', str(self.output))
        self.log.unlink()
        self.prepared(step=10, train_prompts=1000, heldout_prompts=200, config=self.cfg)
        records = self.entrypoint('benchmark', execute_validation=True)
        self.assertEqual(records[-1]['args'][-2:], ['--stop-after-updates', '10'])
        self.prepared(train_prompts=1000, heldout_prompts=250, config=self.cfg)
        self.assertNotEqual(self.launch('benchmark').returncode, 0)
        self.entrypoint('benchmark', execute_validation=True, expect_success=False)
        self.assertEqual(self.submissions(), [])
        self.write(self.inputs / 'request.json', dict(train_pairs=1000, eval_pairs=250, eval_samples=4))
        self.assertNotEqual(self.launch('benchmark').returncode, 0)
        self.assertEqual(self.submissions(), [])


if __name__ == '__main__':
    unittest.main()
