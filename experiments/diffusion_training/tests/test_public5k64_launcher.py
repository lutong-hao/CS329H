"""No-cluster checks for the grouped-bank Slurm workflow and entrypoints."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from distillation.config import Config
from distillation.integrity import digest
from distillation.public_banks import request_settings


REPO = Path(__file__).resolve().parents[1]


class Public5k64LauncherTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name).resolve()
        self.outputs = self.root / 'output'
        self.inputs = self.outputs / 'public5k64-inputs-256-fp32'
        self.bank = self.outputs / 'public5k64-bank'
        self.training = self.outputs / 'public5k64-pres1e-2-256-fp32'
        self.log = self.root / 'submissions.jsonl'
        self.inputs.mkdir(parents=True)
        self.bank.mkdir()
        cfg = Config.load(REPO / 'distillation/configs/public5k64-inputs-256-fp32.json')
        self.cfg = dict(cfg.to_dict(), output=str(self.inputs),
                        prompts=str(self.inputs / 'train-prompts.jsonl'))
        self.write(self.inputs / 'resolved-config.json', self.cfg)
        self.write(self.inputs / 'request.json', dict(train_pairs=5000, eval_pairs=500, eval_samples=4))
        (self.inputs / 'geometry.complete').touch()
        (self.inputs / 'prepared-models.json').write_text('{}')
        for name in ('banks-plan.jsonl', 'original-pairs-plan.jsonl', 'source-index.json'):
            (self.bank / name).write_text('[]')
        self.write(self.bank / 'plan-report.json', dict(request=request_settings(), files={
            name: digest(self.bank / name) for name in (
                'banks-plan.jsonl', 'original-pairs-plan.jsonl', 'source-index.json')}))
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
        command = ['bash', str(REPO / 'cluster/public5k64.sh'), action]
        if method is not None:
            command.append(method)
        return subprocess.run(command, cwd=REPO, env=dict(self.env, **overrides),
                              capture_output=True, text=True)

    def submissions(self):
        return [json.loads(line) for line in self.log.read_text().splitlines()] if self.log.exists() else []

    def assert_success(self, result):
        self.assertEqual(result.returncode, 0, result.stderr)
        for record in self.submissions():
            for arg in ('--parsable', '--account=test-account', '--partition=test-gpu', '--export=ALL'):
                self.assertIn(arg, record['args'])

    def variant(self, *, step=None, **changes):
        self.training.mkdir(parents=True, exist_ok=True)
        self.write(self.training / 'resolved-config.json', {
            **self.cfg, 'output': str(self.training), 'preservation_weight': 0.01, **changes})
        self.write(self.training / 'training-variant.json', dict(source=str(self.inputs)))
        if step is not None:
            checkpoint = self.training / f'checkpoint-{step:06d}'
            checkpoint.mkdir(exist_ok=True)
            for name in ('training-state.pt', 'config.json', 'pytorch_lora_weights.safetensors'):
                (checkpoint / name).write_text(f'test-only {step} {name}')
            self.write(checkpoint / 'checkpoint-integrity.json', dict(step=step, sha256={
                name: digest(checkpoint / name) for name in (
                    'training-state.pt', 'config.json', 'pytorch_lora_weights.safetensors')}))
            (self.training / 'latest-checkpoint.txt').write_text(str(checkpoint)+'\n')

    def test_prepare_submits_only_data_then_dependent_geometry_with_account(self):
        result = self.launch('prepare')
        self.assert_success(result)
        data, geometry = self.submissions()
        self.assertEqual(data['args'][-1], 'cluster/public5k64_prepare.sbatch')
        self.assertEqual(geometry['args'][-2:], ['cluster/public5k64_gpu.sbatch', 'geometry'])
        self.assertIn('--dependency=afterok:1001', geometry['args'])
        self.assertIn('--kill-on-invalid-dep=yes', geometry['args'])
        self.assertIn('--time=2-00:00:00', data['args'])
        self.assertIn('--time=3-00:00:00', geometry['args'])
        self.assertFalse(any(arg.startswith('--gres') for arg in data['args']))
        self.assertIn('--gres=gpu:1', geometry['args'])
        for record in (data, geometry):
            self.assertEqual(record['environment']['PICK_PUBLIC5K_BANK'], str(self.bank))
            self.assertEqual(record['environment']['PICK_PUBLIC5K_INPUTS'], str(self.inputs))

    def test_prepare_requires_complete_unchanged_plan_and_submission_failure_stops_chain(self):
        plan = self.bank / 'plan-report.json'
        saved = plan.read_bytes()
        plan.unlink()
        self.assertNotEqual(self.launch('prepare').returncode, 0)
        self.assertEqual(self.submissions(), [])
        plan.write_bytes(saved)
        shard = self.bank / 'banks-plan.jsonl'
        shard.write_text('changed metadata')
        self.assertNotEqual(self.launch('prepare').returncode, 0)
        self.assertEqual(self.submissions(), [])
        shard.write_text('[]')
        result = self.launch('prepare', TEST_SBATCH_FAIL_CALL='1')
        self.assertNotEqual(result.returncode, 0)
        self.assertEqual(len(self.submissions()), 1)

    def test_min14_prepare_preserves_original_plan_and_isolates_recovery_outputs(self):
        plan = (self.bank / 'plan-report.json').read_bytes()
        result = self.launch('prepare', PICK_PUBLIC5K_MIN_TEACHER_IMAGES='14',
                             PICK_PUBLIC5K_GPU_TYPE='h200nvl')
        self.assert_success(result)
        data, geometry = self.submissions()
        for record in (data, geometry):
            env = record['environment']
            self.assertEqual(env['PICK_PUBLIC5K_BANK'], str(self.bank))
            self.assertEqual(env['PICK_PUBLIC5K_MATERIALIZED'], str(self.bank / 'finalized-min14'))
            self.assertEqual(env['PICK_PUBLIC5K_INPUTS'], str(self.outputs / 'public5k64-inputs-256-min14-fp32'))
            self.assertEqual(env['PICK_PUBLIC5K_CONFIG'], str(REPO / 'distillation/configs/public5k64-inputs-256-min14-fp32.json'))
        self.assertFalse(any(arg.startswith('--gres') for arg in data['args']))
        self.assertIn('--gres=gpu:h200nvl:1', geometry['args'])
        self.assertEqual((self.bank / 'plan-report.json').read_bytes(), plan)

    def test_minimum_profile_validation_and_input_mismatch_prevent_submission(self):
        for minimum in ('0', '15', '14.0', '14 ', '1; echo bad'):
            result = self.launch('prepare', PICK_PUBLIC5K_MIN_TEACHER_IMAGES=minimum)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn('PICK_PUBLIC5K_MIN_TEACHER_IMAGES', result.stderr)
            self.assertEqual(self.submissions(), [])
        for action in ('geometry', 'benchmark'):
            result = self.launch(action, PICK_PUBLIC5K_MIN_TEACHER_IMAGES='14',
                                 PICK_PUBLIC5K_INPUTS=str(self.inputs))
            self.assertNotEqual(result.returncode, 0)
            self.assertEqual(self.submissions(), [])

    def test_min14_benchmark_uses_matching_config_and_separate_variant(self):
        self.write(self.inputs / 'resolved-config.json', dict(self.cfg, min_teacher_samples=14))
        result = self.launch('benchmark', PICK_PUBLIC5K_MIN_TEACHER_IMAGES='14',
                             PICK_PUBLIC5K_INPUTS=str(self.inputs))
        self.assert_success(result)
        prepare, benchmark = self.submissions()
        training = self.outputs / 'public5k64-pres1e-2-256-min14-fp32'
        self.assertEqual(prepare['args'][-5:], ['cluster/variant_prepare.sbatch', str(self.inputs), str(training), '0.01', '625'])
        self.assertEqual(benchmark['args'][-3:], ['cluster/variant.sbatch', str(training), '20'])

    def test_min14_configs_keep_all_nonminimum_numerical_settings(self):
        for suffix in ('-256', ''):
            base = Config.load(REPO / f'distillation/configs/public5k64-inputs{suffix}-fp32.json').to_dict()
            recovered = Config.load(REPO / f'distillation/configs/public5k64-inputs{suffix}-min14-fp32.json').to_dict()
            self.assertEqual(recovered['min_teacher_samples'], 14)
            self.assertEqual(recovered['output'], f'output/public5k64-inputs{suffix}-min14-fp32')
            for key in base.keys() - {'output', 'prompts', 'min_teacher_samples'}:
                self.assertEqual(recovered[key], base[key], key)

    def test_benchmark_prepares_full_budget_and_dependency_then_caps_at_twenty(self):
        before = (self.inputs / 'resolved-config.json').read_bytes()
        self.assert_success(self.launch('benchmark', PICK_TRAIN_STUDENT_BATCH='2', PICK_TRAIN_LEARNING_RATE='1'))
        prepare, benchmark = self.submissions()
        self.assertEqual(prepare['args'][-5:], ['cluster/variant_prepare.sbatch', str(self.inputs), str(self.training), '0.01', '625'])
        self.assertEqual(benchmark['args'][-3:], ['cluster/variant.sbatch', str(self.training), '20'])
        self.assertIn('--dependency=afterok:1001', benchmark['args'])
        self.assertIn('--kill-on-invalid-dep=yes', benchmark['args'])
        env = prepare['environment']
        self.assertEqual(env['PICK_TRAIN_STUDENT_BATCH'], '32')
        self.assertEqual(env['PICK_TRAIN_ACCUMULATION_STEPS'], '8')
        self.assertEqual(env['PICK_TRAIN_GRADIENT_STEPS'], '10')
        self.assertEqual(env['PICK_TRAIN_LEARNING_RATE'], '1e-5')
        self.assertEqual(env['PICK_TRAIN_LINK_INPUTS'], '1')
        self.assertEqual(self.cfg['checkpoint_every'], 200)
        self.assertEqual((self.inputs / 'resolved-config.json').read_bytes(), before)

    def test_selected_gpu_type_applies_only_to_gpu_jobs_for_every_submission_action(self):
        for action in ('prepare', 'geometry', 'benchmark', 'train', 'evaluate'):
            with self.subTest(action=action):
                if self.log.exists():
                    self.log.unlink()
                if action in ('train', 'evaluate'):
                    self.variant(step=20)
                self.assert_success(self.launch(action, PICK_PUBLIC5K_GPU_TYPE='h200nvl'))
                records = self.submissions()
                self.assertEqual(len(records), 2 if action in ('prepare', 'benchmark') else 1)
                for record in records:
                    scripts = [arg for arg in record['args'] if arg.endswith('.sbatch')]
                    self.assertEqual(len(scripts), 1)
                    gpu_requests = [arg for arg in record['args'] if arg.startswith('--gres')]
                    if scripts[0] in ('cluster/public5k64_prepare.sbatch', 'cluster/variant_prepare.sbatch'):
                        self.assertEqual(gpu_requests, [])
                    else:
                        self.assertEqual(gpu_requests, ['--gres=gpu:h200nvl:1'])

    def test_invalid_gpu_type_never_submits_data_or_training(self):
        for gpu_type in ('gpu:h200nvl:1', 'h200nvl:2', 'h200 nvl', '--gres=gpu:2', 'h200nvl\n'):
            for action in ('prepare', 'benchmark'):
                with self.subTest(gpu_type=gpu_type, action=action):
                    result = self.launch(action, PICK_PUBLIC5K_GPU_TYPE=gpu_type)
                    self.assertNotEqual(result.returncode, 0)
                    self.assertIn('PICK_PUBLIC5K_GPU_TYPE', result.stderr)
                    self.assertEqual(self.submissions(), [])

    def test_requested_and_legacy_variants_keep_distinct_weights_and_directories(self):
        for method, weight in (('pres1e-2', '0.01'), ('pres5e-3', '0.005'),
                               ('matching', '0'), ('pres1e-3', '0.001')):
            with self.subTest(method=method):
                if self.log.exists():
                    self.log.unlink()
                self.assert_success(self.launch('benchmark', method))
                prepare, benchmark = self.submissions()
                expected = str(self.outputs / f'public5k64-{method}-256-fp32')
                self.assertEqual(prepare['args'][-3:], [expected, weight, '625'])
                self.assertEqual(benchmark['args'][-2:], [expected, '20'])

    def test_explicit_native_profile_keeps_original_paths_weights_and_missing_policy_compatibility(self):
        native = self.outputs / 'public5k64-inputs-fp32'
        native.mkdir()
        cfg = Config.load(REPO / 'distillation/configs/public5k64-inputs-fp32.json').to_dict()
        cfg.pop('teacher_image_policy')  # A saved input from before this field existed.
        self.write(native / 'resolved-config.json', cfg)
        self.write(native / 'request.json', dict(train_pairs=5000, eval_pairs=500, eval_samples=4))
        (native / 'geometry.complete').touch()
        result = self.launch('benchmark', 'matching', PICK_PUBLIC5K_TEACHER_POLICY='native')
        self.assert_success(result)
        prepare, benchmark = self.submissions()
        expected = str(self.outputs / 'public5k64-matching-fp32')
        self.assertEqual(prepare['args'][-4:], [str(native), expected, '0', '625'])
        self.assertEqual(benchmark['args'][-2:], [expected, '20'])
        self.assertEqual(prepare['environment']['PICK_PUBLIC5K_TAG'], '')
        self.assertEqual(prepare['environment']['PICK_PUBLIC5K_CONFIG'],
                         str(REPO / 'distillation/configs/public5k64-inputs-fp32.json'))

    def test_default_shared_resolution_refuses_native_geometry_or_unknown_policy(self):
        changed = dict(self.cfg)
        changed.pop('teacher_image_policy')
        self.write(self.inputs / 'resolved-config.json', changed)
        result = self.launch('benchmark')
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('experiment protocol', result.stderr)
        result = self.launch('benchmark', PICK_PUBLIC5K_TEACHER_POLICY='unknown')
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('must be student_resolution or native', result.stderr)
        self.assertEqual(self.submissions(), [])

    def test_reject_reusing_an_existing_variant_with_a_different_weight(self):
        self.variant(preservation_weight=0.001)
        result = self.launch('benchmark')
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('different preservation weight', result.stderr)
        self.assertEqual(self.submissions(), [])

    def test_training_requires_verified_twenty_update_checkpoint_and_has_no_cap(self):
        self.variant()
        self.assertNotEqual(self.launch('train').returncode, 0)
        self.variant(step=10)
        result = self.launch('train')
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('Finish the 20-update benchmark', result.stderr)
        self.assertEqual(self.submissions(), [])
        self.variant(step=20)
        self.assert_success(self.launch('train', PICK_TRAIN_WALLTIME='2-00:00:00'))
        record, = self.submissions()
        self.assertEqual(record['args'][-2:], ['cluster/variant.sbatch', str(self.training)])
        self.assertIn('--time=2-00:00:00', record['args'])
        self.log.unlink()
        (self.training / 'checkpoint-000020/training-state.pt').write_text('corrupt')
        self.assertNotEqual(self.launch('train').returncode, 0)
        self.assertEqual(self.submissions(), [])

    def test_reject_old_geometry_and_changed_cadence_before_submitting(self):
        for change in (dict(geometry_anchors='balanced'), dict(variable_teacher_samples=False),
                       dict(geometry_anchor_total=4), dict(ot_sample_policy='fixed'),
                       dict(checkpoint_every=100), dict(updates=1250), dict(strict_numerics=False)):
            self.write(self.inputs / 'resolved-config.json', dict(self.cfg, **change))
            with self.subTest(change=change):
                result = self.launch('benchmark')
                self.assertNotEqual(result.returncode, 0)
                self.assertIn('experiment protocol', result.stderr)
                self.assertEqual(self.submissions(), [])
        self.write(self.inputs / 'resolved-config.json', self.cfg)
        self.write(self.inputs / 'request.json', dict(train_pairs=10000, eval_pairs=500, eval_samples=4))
        self.assertNotEqual(self.launch('benchmark').returncode, 0)

    def test_inspect_without_account_reports_benchmark_runtime(self):
        self.variant(step=20)
        self.write(self.inputs / 'status.json', {'status': 'ready_for_training'})
        (self.training / 'train.jsonl').write_text(''.join(json.dumps(dict(step=i, step_seconds=120.))+'\n' for i in range(1, 21)))
        result = self.launch('inspect', PICK_ACCOUNT='', PICK_PARTITION='')
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn('"logged_updates": 20', result.stdout)
        self.assertIn('"latest_checkpoint_update": 20', result.stdout)
        self.assertIn('"recent_median_seconds_per_update": 120.0', result.stdout)
        self.assertIn('"estimated_remaining_training_hours": 20.166666666666668', result.stdout)
        self.assertIn('"teacher_image_policy": "student_resolution"', result.stdout)
        self.assertIn('"teacher_input_resolution": 256', result.stdout)
        self.assertEqual(self.submissions(), [])

    def entrypoint(self, name, args=(), **overrides):
        python = self.root / 'capture-venv/bin/python'
        python.parent.mkdir(parents=True, exist_ok=True)
        python.write_text(f'''#!{sys.executable}
import json, os, sys
print(json.dumps(dict(args=sys.argv[1:], offline=os.environ.get('HF_HUB_OFFLINE'))))
''')
        python.chmod(0o755)
        env = dict(self.env, PICK_VENV=str(python.parent.parent), SLURM_SUBMIT_DIR=str(REPO))
        env.update(overrides)
        result = subprocess.run(['bash', str(REPO / 'cluster' / name), *args],
                                cwd=REPO, env=env, capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        return [json.loads(line) for line in result.stdout.splitlines()]

    def test_preparation_and_gpu_geometry_use_same_manifest_settings(self):
        materialize, prepare = self.entrypoint('public5k64_prepare.sbatch')
        self.assertEqual(materialize['args'][:4], ['-u', '-m', 'distillation.public_banks', 'materialize'])
        self.assertIn('--max-transfer-gib', materialize['args'])
        self.assertEqual(prepare['offline'], '0')
        geometry, = self.entrypoint('public5k64_gpu.sbatch', ['geometry'])
        self.assertEqual(geometry['offline'], '1')
        for record in (prepare, geometry):
            args = record['args']
            for key, value in (('--train-pairs', '5000'), ('--eval-pairs', '500'), ('--eval-samples', '4'),
                               ('--config', str(REPO / 'distillation/configs/public5k64-inputs-256-fp32.json')),
                               ('--updates', '625'), ('--precision', 'fp32'),
                               ('--manifest', str(self.bank / 'data/comparisons.jsonl')),
                               ('--images', str(self.bank / 'data'))):
                self.assertEqual(args[args.index(key)+1], value)
            self.assertIn('--allow-unlabeled', args)
            self.assertIn('--resume', args)
        self.assertIn('--prepare-only', prepare['args'])
        self.assertEqual(geometry['args'][-3:], ['--stop-after', 'geometry', '--resume'])

    def test_min14_entrypoints_finalize_cached_images_and_share_isolated_manifest(self):
        finalize, prepare = self.entrypoint('public5k64_prepare.sbatch',
                                           PICK_PUBLIC5K_MIN_TEACHER_IMAGES='14')
        args = finalize['args']
        self.assertEqual(args[:4], ['-u', '-m', 'distillation.public_banks', 'finalize-cached'])
        self.assertEqual(args[args.index('--output')+1], str(self.bank))
        self.assertEqual(args[args.index('--finalized-output')+1], str(self.bank / 'finalized-min14'))
        self.assertEqual(args[args.index('--min-teacher-images')+1], '14')
        self.assertNotIn('--max-transfer-gib', args)
        geometry, = self.entrypoint('public5k64_gpu.sbatch', ['geometry'],
                                    PICK_PUBLIC5K_MIN_TEACHER_IMAGES='14')
        for record in (prepare, geometry):
            args = record['args']
            self.assertEqual(args[args.index('--manifest')+1], str(self.bank / 'finalized-min14/data/comparisons.jsonl'))
            self.assertEqual(args[args.index('--images')+1], str(self.bank / 'data'))
            self.assertEqual(args[args.index('--config')+1], str(REPO / 'distillation/configs/public5k64-inputs-256-min14-fp32.json'))

    def test_min14_inspect_reports_recovery_instead_of_original_validation_failure(self):
        recovered = self.bank / 'finalized-min14'
        recovered.mkdir()
        self.write(self.bank / 'materialization-report.json', {'status': 'insufficient_decoded_images'})
        self.write(recovered / 'materialization-report.json', {'status': 'complete', 'minimum': 14})
        result = self.launch('inspect', PICK_PUBLIC5K_MIN_TEACHER_IMAGES='14',
                             PICK_ACCOUNT='', PICK_PARTITION='')
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn('"minimum": 14', result.stdout)
        self.assertNotIn('insufficient_decoded_images', result.stdout)

    def test_gpu_trajectory_evaluation_uses_shared_source_and_200_step_interval(self):
        evaluations = self.outputs / 'evaluations'
        record, = self.entrypoint('public5k64_gpu.sbatch', ['evaluate', str(self.training), str(evaluations)])
        self.assertEqual(record['offline'], '1')
        args = record['args']
        self.assertEqual(args[:3], ['-u', '-m', 'distillation.evaluate_checkpoints'])
        self.assertEqual(args[args.index('--source')+1], str(self.inputs))
        self.assertEqual(args[args.index('--run')+1], str(self.training))
        self.assertEqual(args[args.index('--output')+1], str(evaluations))
        self.assertEqual(args[args.index('--every')+1], '200')
        self.assertIn('--retry-incomplete', args)

    def reduced_profile(self, count=2000, eval_count=500):
        prefix = {1000: "public1k64", 2000: "public2k64"}[count]
        suffix = f"-dev{eval_count}" if eval_count != 500 else ""
        self.inputs = self.outputs / f'{prefix}-inputs-256-min14{suffix}-fp32'
        self.training = self.outputs / f'{prefix}-pres1e-2-256-min14{suffix}-fp32'
        self.inputs.mkdir()
        self.cfg = dict(self.cfg, output=str(self.inputs), updates=250, accumulation_steps=4 if count == 1000 else 8, min_teacher_samples=14)
        self.write(self.inputs / 'resolved-config.json', self.cfg)
        self.write(self.inputs / 'request.json', dict(train_pairs=count, eval_pairs=eval_count, eval_samples=4))
        (self.inputs / 'geometry.complete').touch()
        (self.inputs / 'prepared-models.json').write_text('{}')
        self.env.update(PICK_PUBLIC_TRAIN_PROMPTS=str(count), PICK_PUBLIC5K_MIN_TEACHER_IMAGES='14', PICK_PUBLIC_EVAL_PROMPTS=str(eval_count))

    def test_reduced_profile_benchmark_keeps_both_arms_and_fresh_250_update_budget(self):
        self.reduced_profile()
        for method, weight in (('pres1e-2', '0.01'), ('pres5e-3', '0.005')):
            if self.log.exists():
                self.log.unlink()
            self.assert_success(self.launch('benchmark', method))
            prepare, benchmark = self.submissions()
            target = self.outputs / f'public2k64-{method}-256-min14-fp32'
            self.assertEqual(prepare['args'][-4:], [str(self.inputs), str(target), weight, '250'])
            self.assertEqual(benchmark['args'][-2:], [str(target), '20'])
            self.assertEqual(prepare['environment']['PICK_PUBLIC5K_MATERIALIZED'], str(self.inputs))
            self.assertEqual(prepare['environment']['PICK_PUBLIC_IMAGES'], str(self.inputs / 'data'))
        self.log.unlink()
        self.variant(step=20)
        self.assert_success(self.launch('train'))
        self.log.unlink()
        self.variant(step=251)
        self.assertNotEqual(self.launch('train').returncode, 0)
        self.assertEqual(self.submissions(), [])

    def test_1000_profile_uses_four_prompts_per_update_and_correct_geometry_manifest(self):
        self.reduced_profile(1000)
        self.assert_success(self.launch('benchmark'))
        prepare, benchmark = self.submissions()
        self.assertEqual(prepare['args'][-4:], [str(self.inputs), str(self.training), '0.01', '250'])
        self.assertEqual(benchmark['args'][-2:], [str(self.training), '10'])
        self.assertEqual(prepare['environment']['PICK_TRAIN_ACCUMULATION_STEPS'], '4')
        geometry, = self.entrypoint('public5k64_gpu.sbatch', ['geometry'])
        args = geometry['args']
        for flag, value in (('--train-pairs', '1000'), ('--updates', '250'),
                            ('--manifest', str(self.inputs / 'data/comparisons.jsonl')),
                            ('--images', str(self.inputs / 'data'))):
            self.assertEqual(args[args.index(flag)+1], value)
        self.write(self.inputs / 'subset-report.json', {'counts_by_split': {'train': 1000, 'heldout': 500}})
        self.assertIn('"train": 1000', self.launch('inspect').stdout)

    def test_reduced_geometry_reads_subset_self_manifest_and_matches_budget(self):
        self.reduced_profile()
        self.assert_success(self.launch('geometry'))
        geometry, = self.entrypoint('public5k64_gpu.sbatch', ['geometry'])
        args = geometry['args']
        for option, expected in (('--train-pairs', '2000'), ('--eval-pairs', '500'), ('--updates', '250'),
                ('--manifest', str(self.inputs / 'data/comparisons.jsonl')),
                ('--images', str(self.inputs / 'data'))):
            self.assertEqual(args[args.index(option)+1], expected)
        self.assertEqual(args[args.index('--config')+1],
            str(REPO / 'distillation/configs/public2k64-inputs-256-min14-fp32.json'))
        self.log.unlink()
        self.write(self.inputs / 'request.json', dict(train_pairs=5000, eval_pairs=500, eval_samples=4))
        for action in ('geometry', 'benchmark', 'prepare'):
            self.assertNotEqual(self.launch(action).returncode, 0)
            self.assertEqual(self.submissions(), [])

    def test_invalid_prompt_counts_and_unsupported_reduced_profiles_never_submit(self):
        for count in ('0', '2500', '2000.0', '2000 ', '-2000'):
            self.assertNotEqual(self.launch('prepare', PICK_PUBLIC_TRAIN_PROMPTS=count).returncode, 0)
            self.assertEqual(self.submissions(), [])

    def test_subset_submission_profiles_1000_and_2000_chain_only_preparation_geometry(self):
        queue = self.root / 'bin/squeue'
        queue.write_text('#!/usr/bin/env bash\nprintf "%s" "${TEST_ACTIVE_GEOMETRY:-}"\n')
        queue.chmod(0o755)
        for count, prefix in ((1000, 'public1k64'), (2000, 'public2k64')):
            if self.log.exists():
                self.log.unlink()
            env = dict(self.env, PICK_SUBSET_SOURCE=str(self.inputs), PICK_PUBLIC_TRAIN_PROMPTS=str(count),
                       PICK_PUBLIC5K_GPU_TYPE='h200nvl')
            result = subprocess.run(['bash', str(REPO / 'cluster/public2k64_reduce.sh')], cwd=REPO,
                                    env=env, capture_output=True, text=True)
            self.assert_success(result)
            prepare, geometry = self.submissions()
            target = self.outputs / f'{prefix}-inputs-256-min14-fp32'
            self.assertEqual(prepare['args'][-3:], ['cluster/subset_public2k.sbatch', str(self.inputs), str(target)])
            self.assertIn(f'--job-name={prefix}-subset', prepare['args'])
            self.assertFalse(any(arg.startswith('--gres') for arg in prepare['args']))
            self.assertIn(f'--job-name={prefix}-geometry', geometry['args'])
            self.assertIn('--dependency=afterok:1001', geometry['args'])
            self.assertIn('--gres=gpu:h200nvl:1', geometry['args'])
            self.assertEqual(prepare['environment']['PICK_PUBLIC_TRAIN_PROMPTS'], str(count))
            command, = self.entrypoint('subset_public2k.sbatch', [str(self.inputs), str(target)],
                                      PICK_PUBLIC_TRAIN_PROMPTS=str(count))
            args = command['args']
            self.assertEqual(args[args.index('--train-prompts')+1], str(count))
            self.assertEqual(args[args.index('--config')+1],
                str(REPO / f'distillation/configs/{prefix}-inputs-256-min14-fp32.json'))
        self.log.unlink()
        result = subprocess.run(['bash', str(REPO / 'cluster/public2k64_reduce.sh')], cwd=REPO,
            env=dict(self.env, PICK_SUBSET_SOURCE=str(self.inputs), PICK_PUBLIC_TRAIN_PROMPTS='1000',
                     TEST_ACTIVE_GEOMETRY='public5k64-geometry'), capture_output=True, text=True)
        self.assertNotEqual(result.returncode, 0)
        self.assertEqual(self.submissions(), [])
        for extra in ({}, {'PICK_PUBLIC5K_MIN_TEACHER_IMAGES': '14',
                           'PICK_PUBLIC5K_TEACHER_POLICY': 'native'}):
            self.assertNotEqual(self.launch('prepare', PICK_PUBLIC_TRAIN_PROMPTS='2000', **extra).returncode, 0)
            self.assertEqual(self.submissions(), [])


    def test_benchmark_boundary_override_and_ten_step_resume_are_consistent(self):
        self.reduced_profile(1000)
        self.variant(step=9)
        self.assertNotEqual(self.launch('train').returncode, 0)
        self.assertEqual(self.submissions(), [])
        self.variant(step=10)
        self.assert_success(self.launch('train'))
        self.log.unlink()
        self.assertNotEqual(self.launch('train', PICK_BENCHMARK_UPDATES='20').returncode, 0)
        self.assertEqual(self.submissions(), [])
        self.assert_success(self.launch('benchmark', PICK_BENCHMARK_UPDATES='20'))
        benchmark, = self.submissions()
        self.assertEqual(benchmark['args'][-1], '20')
        self.log.unlink()
        for invalid in ('0', '5', '10.0', '10 ', '21'):
            self.assertNotEqual(self.launch('benchmark', PICK_BENCHMARK_UPDATES=invalid).returncode, 0)
            self.assertEqual(self.submissions(), [])
        evaluation, = self.entrypoint('checkpoint_benchmark.sbatch', [str(self.inputs), str(self.training),
            str(self.training) + '-benchmark-evaluation', 'ot'], SLURM_JOB_ID='123')
        args = evaluation['args']
        self.assertEqual(args[args.index('--steps')+1], '10')


    def test_250_development_profile_is_isolated_and_rejects_old500_sources(self):
        self.reduced_profile(1000, eval_count=250)
        self.assert_success(self.launch('benchmark'))
        prepare, benchmark = self.submissions()
        self.assertIn('-dev250-fp32', str(self.inputs))
        self.assertEqual(prepare['args'][-4:], [str(self.inputs), str(self.training), '0.01', '250'])
        self.assertEqual(benchmark['args'][-1], '10')
        geometry, = self.entrypoint('public5k64_gpu.sbatch', ['geometry'])
        args = geometry['args']
        self.assertEqual(args[args.index('--eval-pairs')+1], '250')
        self.assertEqual(args[args.index('--eval-samples')+1], '4')
        self.assertTrue(args[args.index('--config')+1].endswith('public1k64-inputs-256-min14-dev250-fp32.json'))
        self.log.unlink()
        self.write(self.inputs / 'request.json', dict(train_pairs=1000, eval_pairs=500, eval_samples=4))
        for action in ('geometry', 'benchmark'):
            self.assertNotEqual(self.launch(action).returncode, 0)
            self.assertEqual(self.submissions(), [])
        for kwargs in ({'PICK_PUBLIC_TRAIN_PROMPTS': '2000'}, {'PICK_PUBLIC_EVAL_PROMPTS': '249'},
                       {'PICK_PUBLIC5K_MIN_TEACHER_IMAGES': '16'}):
            self.assertNotEqual(self.launch('benchmark', **kwargs).returncode, 0)
            self.assertEqual(self.submissions(), [])

    def test_development_reduction_reads_current1k_source_and_passes250_quota(self):
        self.reduced_profile(1000)
        queue = self.root / 'bin/squeue'
        queue.write_text('#!/usr/bin/env bash\n'
            'if [[ "$*" == *--states=* ]]; then printf "%s" "${TEST_ACTIVE_GEOMETRY:-}"; '
            'else printf "public1k64-geometry\\n"; fi\n')
        queue.chmod(0o755)
        result = subprocess.run(['bash', str(REPO / 'cluster/public2k64_reduce.sh')], cwd=REPO,
            env=dict(self.env, PICK_PUBLIC_EVAL_PROMPTS='250'), capture_output=True, text=True)
        self.assert_success(result)
        prepare, geometry = self.submissions()
        target = self.inputs.with_name('public1k64-inputs-256-min14-dev250-fp32')
        self.assertEqual(prepare['args'][-2:], [str(self.inputs), str(target)])
        command, = self.entrypoint('subset_public2k.sbatch', [str(self.inputs), str(target)],
                                  PICK_PUBLIC_EVAL_PROMPTS='250')
        args = command['args']
        self.assertEqual(args[args.index('--train-prompts')+1], '1000')
        self.assertEqual(args[args.index('--eval-prompts')+1], '250')
        self.log.unlink()
        result = subprocess.run(['bash', str(REPO / 'cluster/public2k64_reduce.sh')], cwd=REPO,
            env=dict(self.env, PICK_PUBLIC_EVAL_PROMPTS='250', TEST_ACTIVE_GEOMETRY='public1k64-geometry'),
            capture_output=True, text=True)
        self.assertNotEqual(result.returncode, 0)
        self.assertEqual(self.submissions(), [])


    def test_200_development_profile_keeps_training_budget_and_rejects250_source(self):
        self.reduced_profile(1000, eval_count=200)
        self.assert_success(self.launch('benchmark'))
        prepare, benchmark = self.submissions()
        self.assertTrue(str(self.inputs).endswith('public1k64-inputs-256-min14-dev200-fp32'))
        self.assertEqual(prepare['args'][-1], '250')
        self.assertEqual(prepare['environment']['PICK_TRAIN_ACCUMULATION_STEPS'], '4')
        self.assertEqual(benchmark['args'][-1], '10')
        geometry, = self.entrypoint('public5k64_gpu.sbatch', ['geometry'])
        args = geometry['args']
        self.assertEqual(args[args.index('--eval-pairs')+1], '200')
        self.assertEqual(args[args.index('--eval-samples')+1], '4')
        self.assertTrue(args[args.index('--config')+1].endswith('-dev200-fp32.json'))
        queue = self.root / 'bin/squeue'
        queue.write_text('#!/usr/bin/env bash\nexit 0\n')
        queue.chmod(0o755)
        subset, = self.entrypoint('subset_public2k.sbatch', [str(self.inputs), str(self.outputs / 'new')])
        self.assertEqual(subset['args'][subset['args'].index('--eval-prompts')+1], '200')
        self.log.unlink()
        self.write(self.inputs / 'request.json', dict(train_pairs=1000, eval_pairs=250, eval_samples=4))
        for action in ('geometry', 'benchmark'):
            self.assertNotEqual(self.launch(action).returncode, 0)
            self.assertEqual(self.submissions(), [])


if __name__ == '__main__':
    unittest.main()
