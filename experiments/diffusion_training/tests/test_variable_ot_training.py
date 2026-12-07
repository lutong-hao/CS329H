import argparse
import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch

from distillation.config import Config, write_json
from distillation.evaluate_checkpoints import checkpoint_paths, run as evaluate_trajectory
from distillation.integrity import digest
from distillation.prepare import sample_seed
from distillation.teacher_bank import counts, training_samples
from distillation.transport import Transport


class VariableOTTests(unittest.TestCase):
    def test_variable_count_uses_all_real_targets_and_equal_student_count(self):
        cfg = Config(variable_teacher_samples=True, teacher_samples=32, ot_sample_policy='match_teacher')
        rng = torch.Generator().manual_seed(329)
        features = torch.randn(2, 32, 4)
        features[0, 16:] = float('nan')
        bank = dict(teacher_features=features, teacher_counts=torch.tensor([16, 32]))
        actual = counts(bank, feature_key='teacher_features', required=True)
        for i, m in enumerate(actual):
            student_count, indices = training_samples(cfg, int(m), rng)
            self.assertEqual(student_count, int(m))
            self.assertEqual(indices.tolist(), list(range(int(m))))
            target = bank['teacher_features'][i, indices]
            self.assertTrue(torch.isfinite(target).all())
            x = torch.randn(student_count, 4, requires_grad=True)
            geometry = dict(U=torch.eye(4), root=torch.eye(4)[None])
            transport = Transport(.05)
            actual_loss = transport(x[None], target[None], geometry, torch.tensor([0]))
            expected_loss = transport(x[None], features[i, :int(m)][None], geometry, torch.tensor([0]))
            torch.testing.assert_close(actual_loss, expected_loss)
            gradient = torch.autograd.grad(actual_loss, x)[0]
            self.assertEqual(gradient.shape, (int(m), 4))
            self.assertTrue(torch.isfinite(gradient).all())

    def test_legacy_sampling_keeps_fixed_batch_and_rng_selection(self):
        cfg = Config(teacher_samples=8, teacher_batch=4, student_batch=2)
        first, second = torch.Generator().manual_seed(5), torch.Generator().manual_seed(5)
        n, indices = training_samples(cfg, 8, first)
        self.assertEqual(n, 2)
        self.assertEqual(indices.tolist(), torch.randperm(8, generator=second)[:4].tolist())
        self.assertEqual(counts({'features': torch.zeros(3, 8, 4)}).tolist(), [8, 8, 8])
        with self.assertRaisesRegex(ValueError, 'Fixed OT'):
            training_samples(cfg, 7, first)

    def test_reject_missing_invalid_counts_or_padding_mask(self):
        base = dict(features=torch.zeros(2, 32, 3))
        for value in (None, torch.tensor([16.5, 32]), torch.tensor([16]), torch.tensor([1, 32]), torch.tensor([16, 33])):
            bank = copy.deepcopy(base)
            if value is not None:
                bank['teacher_counts'] = value
            with self.subTest(value=value), self.assertRaises(ValueError):
                counts(bank, required=True)
        bank = dict(base, teacher_counts=torch.tensor([16, 32]), teacher_mask=torch.ones(2, 32, dtype=torch.bool))
        with self.assertRaisesRegex(ValueError, 'mask'):
            counts(bank, required=True)


class CheckpointTrajectoryTests(unittest.TestCase):
    def fixture(self, root):
        training, source = root / 'training', root / 'source'
        training.mkdir()
        (source / 'data').mkdir(parents=True)
        cfg = Config(updates=400, checkpoint_every=200)
        write_json(training / 'train-config.json', cfg.to_dict())
        for step in (20, 200, 400):
            checkpoint = training / f'checkpoint-{step:06d}'
            checkpoint.mkdir()
            for name in ('pytorch_lora_weights.safetensors', 'training-state.pt', 'config.json'):
                (checkpoint / name).write_text(f'{step} {name}')
            write_json(checkpoint / 'checkpoint-integrity.json', dict(step=step, sha256={
                name: digest(checkpoint / name) for name in (
                    'pytorch_lora_weights.safetensors', 'training-state.pt', 'config.json')}))
        rows = [{'prompt_id': i, 'split': 'heldout'} for i in (5, 6)]
        (source / 'data/comparisons.jsonl').write_text(''.join(json.dumps(row)+'\n' for row in rows))
        contract = dict(source=str(source.resolve()), heldout_prompts=2, samples_per_prompt=4,
                        generation={'seed': 329})
        return training, source, contract

    def write_evaluation(self, output, contract):
        output.mkdir()
        write_json(output / 'status.json', {'status': 'complete'})
        write_json(output / 'evaluation-contract.json', contract)
        write_json(output / 'evaluation-report.json', dict(
            heldout_prompts=2, samples_per_prompt=4, metrics={'pickscore_gain': {'mean': .1}}))
        records = [dict(prompt_id=i, samples=[dict(
            seed=sample_seed(329, 'heldout-evaluation', i, j),
            original_pickscore=10., adapted_pickscore=10.1) for j in range(4)]) for i in (5, 6)]
        (output / 'evaluation.jsonl').write_text(''.join(json.dumps(row)+'\n' for row in records))

    def test_skip_benchmark_keep_interval_and_final_verify_receipts(self):
        with tempfile.TemporaryDirectory() as tmp:
            training, _, _ = self.fixture(Path(tmp))
            self.assertEqual([step for step, _ in checkpoint_paths(training)], [200, 400])
            (training / 'checkpoint-000200/training-state.pt').write_text('corrupted')
            with self.assertRaisesRegex(ValueError, 'changed'):
                checkpoint_paths(training)

    def test_explicit_benchmark_selection_never_includes_other_checkpoints(self):
        with tempfile.TemporaryDirectory() as tmp:
            training, _, _ = self.fixture(Path(tmp))
            self.assertEqual([step for step, _ in checkpoint_paths(training, steps=[20])], [20])
            for steps in ([21], [20, 20], [0], [-1], [], [True]):
                with self.subTest(steps=steps), self.assertRaises(ValueError):
                    checkpoint_paths(training, steps=steps)

    def test_final_checkpoint_is_kept_even_off_the_200_update_cadence(self):
        with tempfile.TemporaryDirectory() as tmp:
            training, _, _ = self.fixture(Path(tmp))
            cfg = Config.load(training / 'train-config.json')
            cfg.updates = 625
            write_json(training / 'train-config.json', cfg.to_dict())
            final = training / 'checkpoint-000625'
            final.mkdir()
            for name in ('pytorch_lora_weights.safetensors', 'training-state.pt', 'config.json'):
                (final / name).write_text(f'625 {name}')
            write_json(final / 'checkpoint-integrity.json', dict(step=625, sha256={
                name: digest(final / name) for name in (
                    'pytorch_lora_weights.safetensors', 'training-state.pt', 'config.json')}))
            self.assertEqual([step for step, _ in checkpoint_paths(training)], [200, 400, 625])

    def test_evaluate_once_resume_verified_results_and_reject_tampering(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            training, source, contract = self.fixture(root)
            args = argparse.Namespace(source=source, run=training, output=root / 'trajectory', every=None)
            def execute(command, **kwargs):
                self.write_evaluation(Path(command[command.index('--output')+1]), contract)
            with patch('distillation.evaluate_checkpoints.validate_inputs', return_value=(None, 4, contract)), \
                    patch('distillation.evaluate_checkpoints.subprocess.run', side_effect=execute) as process:
                result = evaluate_trajectory(args)
                self.assertEqual([record['step'] for record in result], [200, 400])
                self.assertEqual(process.call_count, 2)
                evaluate_trajectory(args)
                self.assertEqual(process.call_count, 2)
                path = args.output / 'checkpoint-000200/evaluation.jsonl'
                path.write_text(path.read_text()+'\n')
                with self.assertRaisesRegex(ValueError, 'changed'):
                    evaluate_trajectory(args)
                self.assertEqual(process.call_count, 2)

    def test_live_evaluation_ignores_future_checkpoints_and_reuses_completed_results(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            training, source, contract = self.fixture(root)
            args = argparse.Namespace(source=source, run=training, output=root / 'trajectory',
                                      every=200, through_step=200)
            def execute(command, **kwargs):
                self.write_evaluation(Path(command[command.index('--output') + 1]), contract)
            with patch('distillation.evaluate_checkpoints.validate_inputs', return_value=(None, 4, contract)), \
                    patch('distillation.evaluate_checkpoints.subprocess.run', side_effect=execute) as process:
                self.assertEqual([r['step'] for r in evaluate_trajectory(args)], [200])
                self.assertEqual(json.loads((args.output / 'trajectory.json').read_text())['status'], 'running')
                args.through_step = 400
                self.assertEqual([r['step'] for r in evaluate_trajectory(args)], [200, 400])
                self.assertEqual(process.call_count, 2)
                self.assertEqual(json.loads((args.output / 'trajectory.json').read_text())['status'], 'complete')
                args.through_step = 200
                with self.assertRaisesRegex(ValueError, 'later checkpoint'):
                    evaluate_trajectory(args)

    def test_existing_failed_evaluation_is_not_overwritten(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            training, source, contract = self.fixture(root)
            output = root / 'trajectory'
            failed = output / 'checkpoint-000200'
            failed.mkdir(parents=True)
            write_json(failed / 'status.json', {'status': 'failed'})
            args = argparse.Namespace(source=source, run=training, output=output, every=None)
            with patch('distillation.evaluate_checkpoints.validate_inputs', return_value=(None, 4, contract)), \
                    patch('distillation.evaluate_checkpoints.subprocess.run') as process:
                with self.assertRaisesRegex(ValueError, 'incomplete'):
                    evaluate_trajectory(args)
                process.assert_not_called()

    def test_explicit_incomplete_retry_preserves_attempt_before_rerun(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            training, source, contract = self.fixture(root)
            output = root / 'trajectory'
            failed = output / 'checkpoint-000200'
            failed.mkdir(parents=True)
            write_json(failed / 'status.json', {'status': 'failed'})
            (failed / 'partial.log').write_text('preserve this diagnostic evidence')
            args = argparse.Namespace(source=source, run=training, output=output, every=None,
                                      retry_incomplete=True)
            def execute(command, **kwargs):
                self.write_evaluation(Path(command[command.index('--output')+1]), contract)
            with patch('distillation.evaluate_checkpoints.validate_inputs', return_value=(None, 4, contract)), \
                    patch('distillation.evaluate_checkpoints.subprocess.run', side_effect=execute) as process:
                evaluate_trajectory(args)
                self.assertEqual(process.call_count, 2)
            attempts = list(output.glob('checkpoint-000200.incomplete-*'))
            self.assertEqual(len(attempts), 1)
            self.assertEqual((attempts[0] / 'partial.log').read_text(), 'preserve this diagnostic evidence')


if __name__ == '__main__':
    unittest.main()
