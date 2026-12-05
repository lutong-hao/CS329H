import os
from pathlib import Path
import subprocess
import tempfile
import unittest

from distillation.config import Config


REPO = Path(__file__).resolve().parents[1]


class ClusterProfileTests(unittest.TestCase):
    def profile(self, name, **overrides):
        # Do not inherit a user's private cluster configuration or shell startup.
        env = {key: value for key, value in os.environ.items()
               if not key.startswith('PICK_') and key not in ('BASH_ENV', 'ENV')}
        env.update(overrides)
        return subprocess.run(
            ['bash', '--noprofile', '--norc', '-c',
             'set -euo pipefail\nsource "$1"\npick_profile "$2"\n'
             'printf \'%s\\0\' "$PICK_OUTPUT_DIR" "${PICK_EXPERIMENT_ARGS[@]}"',
             'profile-test', str(REPO / 'cluster/env.sh'), name],
            env=env, capture_output=True, check=False)

    def values(self, result):
        self.assertEqual(result.returncode, 0, result.stderr.decode())
        parts = result.stdout.decode().split('\0')
        self.assertEqual(parts.pop(), '')
        output, args = parts[0], parts[1:]
        self.assertEqual(len(args) % 2, 0)
        flags = args[::2]
        self.assertEqual(len(flags), len(set(flags)), 'Duplicate argument can override an intended setting')
        return output, dict(zip(flags, args[1::2]))

    def test_public10k_selects_requested_data_budget_and_fresh_output(self):
        output, args = self.values(self.profile('public10k', PICK_SOURCE='comparisons'))
        self.assertEqual(args['--train-pairs'], '10000')
        self.assertEqual(args['--eval-pairs'], '500')
        self.assertEqual(args['--eval-samples'], '4')
        self.assertEqual(args['--updates'], '1250')
        self.assertEqual(args['--max-rows'], '1000000')
        self.assertEqual(args['--precision'], 'fp32')
        self.assertEqual(Path(args['--config']), REPO / 'distillation/configs/public10k-balanced2-fp32.json')
        self.assertEqual(Path(output), REPO / 'output/public10k-balanced2-pres5e-3-fp32')
        self.assertEqual(args['--output'], output)
        self.assertNotIn('--manifest', args)
        self.assertNotIn('--images', args)
        self.assertNotIn('--allow-unlabeled', args)

    def test_public10k_requires_explicit_public_comparison_source(self):
        for overrides in ({}, {'PICK_SOURCE': 'generated'}):
            with self.subTest(overrides=overrides):
                result = self.profile('public10k', **overrides)
                self.assertEqual(result.returncode, 2)
                self.assertIn('requires PICK_SOURCE=comparisons', result.stderr.decode())
                self.assertEqual(result.stdout, b'')

    def test_public10k_inputs_keeps_data_budget_separate_from_historical_training_preset(self):
        output, args = self.values(self.profile('public10k-inputs', PICK_SOURCE='comparisons'))
        cfg = Config.load(args['--config'])
        self.assertEqual(Path(output), REPO / 'output/public10k-inputs-fp32')
        self.assertEqual((args['--train-pairs'], args['--eval-pairs'], args['--eval-samples']),
                         ('10000', '500', '4'))
        self.assertEqual(cfg.gradient_steps, cfg.student_steps)
        self.assertEqual(cfg.preservation_weight, 0)
        self.assertEqual(cfg.precision, 'fp32')
        self.assertTrue(cfg.strict_numerics)
        self.assertEqual(cfg.student_batch * cfg.accumulation_steps, 32)
        self.assertEqual(cfg.updates * cfg.accumulation_steps, 10000)
        self.assertEqual((cfg.geometry_anchors, cfg.anchors_per_source), ('balanced', 2))

    def test_legacy_comparison_pilot_preserves_its_smaller_data_and_budget(self):
        output, args = self.values(self.profile('pilot', PICK_SOURCE='comparisons'))
        self.assertEqual(args['--train-pairs'], '512')
        self.assertEqual(args['--eval-pairs'], '128')
        self.assertEqual(args['--eval-samples'], '2')
        self.assertEqual(args['--updates'], '100')
        self.assertEqual(args['--max-rows'], '100000')
        self.assertEqual(Path(args['--config']), REPO / 'distillation/configs/comparison64.json')
        self.assertEqual(Path(output), REPO / 'output/comparisons-pilot')

    def test_public10k_config_is_valid_and_covers_one_shuffled_prompt_epoch(self):
        _, args = self.values(self.profile('public10k', PICK_SOURCE='comparisons'))
        cfg = Config.load(args['--config'])
        self.assertEqual(cfg.teacher_source, 'cached_comparisons')
        self.assertEqual(cfg.geometry_anchors, 'balanced')
        self.assertEqual(cfg.teacher_samples, 2)
        self.assertEqual(cfg.teacher_batch, 2)
        self.assertEqual(cfg.anchors_per_source, 2)
        self.assertEqual(cfg.student_batch, 4)
        self.assertEqual(cfg.accumulation_steps, 8)
        self.assertEqual(cfg.prompt_sampling, 'shuffled_epochs')
        self.assertEqual(cfg.updates, int(args['--updates']))
        self.assertEqual(cfg.updates * cfg.accumulation_steps, int(args['--train-pairs']))
        self.assertAlmostEqual(cfg.preservation_weight, .005)
        self.assertAlmostEqual(cfg.learning_rate, 1e-5)
        self.assertEqual(cfg.precision, 'fp32')
        self.assertTrue(cfg.strict_numerics)

    def test_cluster_shell_scripts_parse_without_running_jobs(self):
        paths = sorted((REPO / 'cluster').glob('*.sh')) + sorted((REPO / 'cluster').glob('*.sbatch'))
        self.assertTrue(paths)
        for path in paths:
            with self.subTest(script=path.name):
                result = subprocess.run(['bash', '-n', str(path)], capture_output=True, text=True)
                self.assertEqual(result.returncode, 0, result.stderr)

    def test_benchmark_launcher_keeps_full_request_and_uses_workflow_resume(self):
        # Exercise the real shell entrypoint without models, CUDA or Slurm.
        # A direct --stage train call would bypass preparation's resolved data
        # and request validation, so the cap must travel through the workflow.
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            python = root / 'venv/bin/python'
            python.parent.mkdir(parents=True)
            python.write_text('#!/usr/bin/env bash\nprintf \'%s\\0\' "$@"\n')
            python.chmod(0o755)
            output = root / 'output/custom-strict-run'
            output.mkdir(parents=True)
            for name in ('request.json', 'resolved-config.json', 'prepared-models.json', 'geometry.complete'):
                (output / name).touch()
            env = {key: value for key, value in os.environ.items()
                   if not key.startswith('PICK_') and key not in ('BASH_ENV', 'ENV')}
            env.update(SLURM_SUBMIT_DIR=str(REPO), PICK_SOURCE='comparisons',
                       PICK_VENV=str(python.parent.parent), PICK_OUTPUT_ROOT=str(output.parent),
                       PICK_RUN_NAME=output.name)
            result = subprocess.run(['bash', str(REPO / 'cluster/gpu.sbatch'), 'benchmark10k'],
                                    env=env, capture_output=True, check=False)
            self.assertEqual(result.returncode, 0, result.stderr.decode())
            args = result.stdout.decode().rstrip('\0').split('\0')
            self.assertEqual(args[:3], ['-u', '-m', 'distillation.experiment'])
            self.assertEqual(args[-1], '--resume')
            self.assertNotIn('--stage', args)
            flags = dict(zip(args[3:-1:2], args[4:-1:2]))
            self.assertEqual(flags['--output'], str(output))
            self.assertEqual(flags['--updates'], '1250')
            self.assertEqual(flags['--stop-after-updates'], '20')
            self.assertEqual(flags['--precision'], 'fp32')


if __name__ == '__main__':
    unittest.main()
