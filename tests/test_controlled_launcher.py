"""Exercise diagnostic launcher overrides without Slurm or model downloads."""
import os
from pathlib import Path
import subprocess
import tempfile
import unittest

from distillation.controlled_diagnostic import parser, validate_args


REPO = Path(__file__).resolve().parents[1]


class ControlledLauncherTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.python = self.root / 'venv/bin/python'
        self.python.parent.mkdir(parents=True)
        self.python.write_text('#!/usr/bin/env bash\nprintf \'%s\\0\' "$@"\n')
        self.python.chmod(0o755)

    def launch(self, **overrides):
        env = {key: value for key, value in os.environ.items()
               if not key.startswith('PICK_') and key not in ('BASH_ENV', 'ENV')}
        env.update(SLURM_SUBMIT_DIR=str(REPO), SLURM_ARRAY_TASK_ID='1',
                   PICK_VENV=str(self.python.parent.parent), **overrides)
        return subprocess.run(['bash', str(REPO / 'cluster/controlled.sbatch'),
                               str(self.root / 'source'), str(self.root / 'controls')],
                              env=env, capture_output=True, text=True)

    def args(self, result):
        self.assertEqual(result.returncode, 0, result.stderr)
        args = result.stdout.rstrip('\0').split('\0')
        self.assertEqual(args[:3], ['-u', '-m', 'distillation.controlled_diagnostic'])
        flags = args[3:]
        self.assertEqual(len([flag for flag in flags if flag == '--learning-rate']), 1)
        return parser().parse_args(flags)

    def test_defaults_preserve_learning_rate_and_source_gradient_settings(self):
        args = self.args(self.launch())
        validate_args(args)
        self.assertEqual(args.learning_rate, 1e-5)
        self.assertIsNone(args.max_grad_norm)
        self.assertIsNone(args.gradient_steps)
        self.assertIsNone(args.initial_state)
        self.assertEqual(args.mode, 'selective')
        self.assertEqual(args.preservation_weight, 0)

    def test_override_flags_reach_existing_validation_and_preserve_path_spaces(self):
        initial = self.root / 'shared initialization.pt'
        initial.touch()
        args = self.args(self.launch(PICK_DIAGNOSTIC_GRADIENT_STEPS='10',
                                    PICK_DIAGNOSTIC_LEARNING_RATE='1e-6',
                                    PICK_DIAGNOSTIC_MAX_GRAD_NORM='1',
                                    PICK_DIAGNOSTIC_INITIAL_STATE=str(initial)))
        validate_args(args)
        self.assertEqual(args.gradient_steps, 10)
        self.assertEqual(args.learning_rate, 1e-6)
        self.assertEqual(args.max_grad_norm, 1)
        self.assertEqual(args.initial_state, initial)

    def test_fractional_update_values_are_forwarded_as_separate_arguments(self):
        args = self.args(self.launch(PICK_DIAGNOSTIC_CHECK_FROZEN_UPDATE='1',
                                    PICK_DIAGNOSTIC_UPDATE_SCALES='1 0.5 0.25 0.1'))
        validate_args(args)
        self.assertEqual(args.update_scales, [1., .5, .25, .1])
        self.assertTrue(args.check_frozen_update)

    def test_nonfinite_or_nonpositive_optimizer_overrides_are_rejected(self):
        for key, flag in (('PICK_DIAGNOSTIC_LEARNING_RATE', '--learning-rate'),
                          ('PICK_DIAGNOSTIC_MAX_GRAD_NORM', '--max-grad-norm')):
            for value in ('nan', 'inf', '0', '-1'):
                with self.subTest(key=key, value=value):
                    args = self.args(self.launch(**{key: value}))
                    with self.assertRaisesRegex(ValueError, flag):
                        validate_args(args)

    def test_invalid_gradient_cutoff_and_missing_state_fail_before_launch(self):
        for value in ('0', '-1', '1.5', 'nan', '1 2'):
            with self.subTest(value=value):
                result = self.launch(PICK_DIAGNOSTIC_GRADIENT_STEPS=value)
                self.assertEqual(result.returncode, 2)
                self.assertIn('must be a positive integer', result.stderr)
                self.assertEqual(result.stdout, '')
        result = self.launch(PICK_DIAGNOSTIC_INITIAL_STATE=str(self.root / 'missing.pt'))
        self.assertEqual(result.returncode, 2)
        self.assertIn('must be a readable step-zero state file', result.stderr)
        self.assertEqual(result.stdout, '')


if __name__ == '__main__':
    unittest.main()
