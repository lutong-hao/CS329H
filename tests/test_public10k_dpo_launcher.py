"""Exercise the public DPO submission contract without a cluster or GPU."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from distillation.config import Config


REPO = Path(__file__).resolve().parents[1]


class Public10kDPOLauncherTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name).resolve()
        self.inputs = self.root / 'output/public10k-inputs-fp32'
        self.output = self.root / 'output/public10k-dpo-pickscore-beta5000-lr1e-5-fp32'
        self.inputs.mkdir(parents=True)
        self.cfg = Config.load(REPO / 'distillation/configs/public10k-inputs-fp32.json').to_dict()
        self.write(self.inputs / 'resolved-config.json', self.cfg)
        self.write(self.inputs / 'request.json', dict(train_pairs=10000, eval_pairs=500, eval_samples=4))
        self.write(self.inputs / 'data-audit.json', dict(status='complete', selection=dict(counts=dict(train=10000, heldout=500))))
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
print('12345;cluster')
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
        return subprocess.run(['bash', str(REPO / 'cluster/public10k_dpo.sh'), action], cwd=REPO,
                              env=dict(self.env, **env), capture_output=True, text=True)

    def submissions(self):
        return [json.loads(line) for line in self.log.read_text().splitlines()] if self.log.exists() else []

    def prepared(self, checkpoint=True, **changes):
        self.output.mkdir(parents=True, exist_ok=True)
        record = dict(schema_version=2, source_run=str(self.inputs), preference_source='pickscore',
                      beta=5000.0, train_pairs=10000, heldout_pairs=500, eligible_pairs=10000,
                      tied_pairs=0, config=dict(self.cfg))
        record.update(changes)
        self.write(self.output / 'dpo-config.json', record)
        if checkpoint:
            directory = self.output / 'checkpoint-000020'
            directory.mkdir(exist_ok=True)
            (directory / 'training-state.pt').touch()
            self.write(directory / 'dpo-checkpoint.json', dict(step=20))
            (self.output / 'latest-checkpoint.txt').write_text(str(directory) + '\n')

    def test_benchmark_submits_one_gpu_with_explicit_budget_and_account(self):
        result = self.launch('benchmark')
        self.assertEqual(result.returncode, 0, result.stderr)
        submission, = self.submissions()
        for flag in ('--account=account', '--partition=partition', '--time=04:00:00', '--export=ALL'):
            self.assertIn(flag, submission)
        self.assertEqual(submission[-6:], ['cluster/dpo_public10k.sbatch', str(self.inputs), str(self.output),
                                          'benchmark', '5000', '1e-5'])
        self.assertIn('12345', result.stdout)
        self.assertFalse(self.output.exists())

    def test_train_requires_benchmark_checkpoint(self):
        for state in ('missing', 'prepared-only', 'benchmark'):
            with self.subTest(state=state):
                if state != 'missing':
                    self.prepared(checkpoint=state == 'benchmark')
                result = self.launch('train')
                self.assertEqual(result.returncode == 0, state == 'benchmark', result.stderr)
        submission, = self.submissions()
        self.assertIn('--time=24:00:00', submission)
        self.assertEqual(submission[-3], 'train')

    def test_mismatched_source_settings_never_submit(self):
        for key, value in dict(student_resolution=512, precision='fp16', strict_numerics=False,
                               lora_rank=16, prompt_sampling='with_replacement').items():
            with self.subTest(key=key):
                self.write(self.inputs / 'resolved-config.json', dict(self.cfg, **{key: value}))
                result = self.launch('benchmark')
                self.assertNotEqual(result.returncode, 0)
                self.assertEqual(self.submissions(), [])

    def test_missing_audit_or_geometry_never_submit(self):
        (self.inputs / 'data-audit.json').unlink()
        self.assertNotEqual(self.launch('benchmark').returncode, 0)
        (self.inputs / 'geometry.complete').unlink()
        self.assertNotEqual(self.launch('benchmark').returncode, 0)
        self.assertEqual(self.submissions(), [])

    def test_wrong_data_or_eval_counts_never_submit(self):
        for request in (dict(train_pairs=500, eval_pairs=50, eval_samples=2),
                        dict(train_pairs=10000, eval_pairs=500, eval_samples=2)):
            self.write(self.inputs / 'request.json', request)
            self.assertNotEqual(self.launch('benchmark').returncode, 0)
        self.assertEqual(self.submissions(), [])

    def test_prepared_labels_beta_or_budget_cannot_change_on_resume(self):
        for changes in (dict(preference_source='human'), dict(beta=100),
                        dict(config=dict(self.cfg, accumulation_steps=1)), dict(schema_version=1)):
            with self.subTest(changes=changes):
                self.prepared(checkpoint=False, **changes)
                self.assertNotEqual(self.launch('benchmark').returncode, 0)
                self.assertEqual(self.submissions(), [])

    def test_invalid_hyperparameters_and_overlap_never_submit(self):
        for env in (dict(PICK_DPO_BETA='nan'), dict(PICK_DPO_LEARNING_RATE='-1'),
                    dict(PICK_DPO_BETA='not-a-number'), dict(PICK_PUBLIC10K_DPO=str(self.inputs / 'dpo'))):
            with self.subTest(env=env):
                self.assertNotEqual(self.launch('benchmark', **env).returncode, 0)
                self.assertEqual(self.submissions(), [])

    def test_inspect_needs_no_scheduler_account(self):
        result = self.launch('inspect', PICK_ACCOUNT='', PICK_PARTITION='')
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn('DPO training:', result.stdout)
        self.assertEqual(self.submissions(), [])

    def test_scheduler_error_is_not_reported_as_success(self):
        result = self.launch('benchmark', TEST_SBATCH_FAIL='1')
        self.assertNotEqual(result.returncode, 0)
        self.assertNotIn('DPO benchmark:', result.stdout)
        self.assertEqual(len(self.submissions()), 1)

    def test_benchmark_entrypoint_passes_new_core_options_and_does_not_evaluate(self):
        # Run the real batch shell through a fake Python executable; only the
        # submitted command contract is tested here, core code has CPU tests.
        python = self.root / 'recorder/bin/python'
        python.parent.mkdir(parents=True)
        calls = self.root / 'python-calls.jsonl'
        python.write_text(f'''#!{sys.executable}
import json, os, sys
from pathlib import Path
with Path(os.environ['TEST_PYTHON_LOG']).open('a') as stream:
    stream.write(json.dumps(sys.argv[1:]) + '\\n')
if '-' in sys.argv[1:]:
    sys.stdin.read()
''')
        python.chmod(0o755)
        result = subprocess.run(['bash', 'cluster/dpo_public10k.sbatch', str(self.inputs),
                                 str(self.output), 'benchmark', '5000', '1e-5'], cwd=REPO,
                                env=dict(self.env, PICK_VENV=str(python.parent.parent),
                                         TEST_PYTHON_LOG=str(calls), SLURM_SUBMIT_DIR=str(REPO)),
                                capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        prepare, validate, train = [json.loads(line) for line in calls.read_text().splitlines()]
        self.assertEqual(prepare[:4], ['-u', '-m', 'distillation.dpo', 'prepare'])
        for flag, value in (('--updates', '1250'), ('--accumulation-steps', '8'),
                            ('--preference-source', 'pickscore'), ('--checkpoint-every', '50')):
            self.assertEqual(prepare[prepare.index(flag) + 1], value)
        self.assertIn('--resume', prepare)
        self.assertEqual(train, ['-u', '-m', 'distillation.dpo', 'train', '--output', str(self.output),
                                 '--resume', '--stop-after-updates', '20'])


if __name__ == '__main__':
    unittest.main()
