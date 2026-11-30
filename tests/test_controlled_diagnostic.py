"""CPU-only source-contract, scheduling, objective and replay correctness tests."""
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from distillation.config import Config, protocol
from distillation.controlled_diagnostic import (fixed_plan, objective_value, parser,
    replay_backward, scheduled_prompt, source_inputs, validate_args)


class ControlledDiagnosticTests(unittest.TestCase):
    def test_help_requires_no_third_party_packages(self):
        result = subprocess.run([sys.executable, '-S', '-m', 'distillation.controlled_diagnostic', '--help'],
                                capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn('--preservation-weight', result.stdout)

    def test_fixed_schedule_has_no_noise_resampling_or_heldout_ids(self):
        plan = fixed_plan(500, 4, 329)
        self.assertEqual(plan, fixed_plan(500, 4, 329))
        self.assertEqual(len({row['prompt_id'] for row in plan}), 4)
        self.assertTrue(all(0 <= row['prompt_id'] < 500 for row in plan))
        self.assertTrue(all(row['teacher_indices'] == [0, 1] for row in plan))
        self.assertEqual(len({seed for row in plan for seed in row['student_seeds']}), 8)
        schedule = [scheduled_prompt(plan, i) for i in range(100)]
        self.assertTrue(all(schedule.count(row) == 25 for row in plan))
        self.assertEqual(schedule[0], schedule[4])

    def test_modes_change_only_explicit_objective(self):
        losses = dict(selective_transport=2., euclidean_transport=5., negative_pickscore=-7., preservation=3.)
        self.assertAlmostEqual(objective_value(losses, 'selective', .01), 2.03)
        self.assertEqual(objective_value(losses, 'selective', 0), 2)
        self.assertEqual(objective_value(losses, 'euclidean', 0), 5)
        self.assertEqual(objective_value(losses, 'reward', 0), -7)
        with self.assertRaises(ValueError):
            objective_value(losses, 'selective', float('nan'))

    def test_refuses_source_child_existing_output_and_unbounded_updates(self):
        with tempfile.TemporaryDirectory() as temp:
            source = Path(temp) / 'source'; source.mkdir()
            def args(output):
                return parser().parse_args(['--source', str(source), '--output', str(output)])
            with self.assertRaisesRegex(ValueError, 'outside'):
                validate_args(args(source / 'child'))
            existing = Path(temp) / 'existing'; existing.mkdir()
            with self.assertRaises(FileExistsError):
                validate_args(args(existing))
            request = args(Path(temp) / 'fresh'); request.updates = 201
            with self.assertRaisesRegex(ValueError, 'updates'):
                validate_args(request)

    def make_source(self, root):
        (root / 'data').mkdir()
        prompts = [f'Training prompt {i}' for i in range(4)]
        rows = [dict(prompt_id=i, prompt=prompt, split='train', images=['a.png', 'b.png'])
                for i, prompt in enumerate(prompts)]
        rows.append(dict(prompt_id=4, prompt='Held out prompt', split='heldout', images=['c.png', 'd.png']))
        manifest = root / 'data/comparisons.jsonl'
        manifest.write_text(''.join(json.dumps(row) + '\n' for row in rows))
        digest = hashlib.sha256(manifest.read_bytes()).hexdigest()
        cfg = replace(Config(), teacher_source='cached_comparisons', teacher_samples=2,
                      teacher_batch=2, anchors_per_source=2, student_batch=2,
                      comparison_manifest_sha256=digest, teacher_revision=digest,
                      student_revision='a' * 40, pickscore_revision='b' * 40, processor_revision='c' * 40)
        (root / 'train-config.json').write_text(json.dumps(cfg.to_dict()))
        (root / 'train-prompts.jsonl').write_text(''.join(json.dumps({'prompt': p}) + '\n' for p in prompts))
        (root / 'protocol.json').write_text(json.dumps(protocol(cfg, prompts)))
        (root / 'geometry.pt').write_bytes(b'opaque geometry is loaded/checked only in GPU runner')
        return cfg, prompts, rows

    def test_source_metadata_is_readonly_and_rejects_heldout_overlap(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            cfg, prompts, rows = self.make_source(root)
            before = {str(p): p.read_bytes() for p in root.rglob('*') if p.is_file()}
            actual, selected, hashes = source_inputs(root)
            self.assertEqual(actual, cfg)
            self.assertEqual(selected, prompts)
            self.assertEqual(len(hashes), 5)
            self.assertEqual(before, {str(p): p.read_bytes() for p in root.rglob('*') if p.is_file()})
            rows[-1]['prompt'] = '  TRAINING   prompt 0 '
            (root / 'data/comparisons.jsonl').write_text(''.join(json.dumps(row) + '\n' for row in rows))
            with self.assertRaisesRegex(ValueError, 'overlap'):
                source_inputs(root)

    def test_source_rejects_manifest_and_order_changes(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp); _, _, rows = self.make_source(root)
            rows[0]['images'][0] = 'changed.png'
            (root / 'data/comparisons.jsonl').write_text(''.join(json.dumps(row) + '\n' for row in rows))
            with self.assertRaisesRegex(ValueError, 'pinned source hash'):
                source_inputs(root)
            rows[0]['prompt_id'] = 99
            (root / 'data/comparisons.jsonl').write_text(''.join(json.dumps(row) + '\n' for row in rows))
            with self.assertRaisesRegex(ValueError, 'ordering'):
                source_inputs(root)

    def test_actual_replay_matches_coupled_multisample_chain_rule(self):
        import torch
        from distillation.probe import compare_features
        parameter = torch.nn.Parameter(torch.tensor([[.2, -.1], [.3, .4]]))
        seeds = [11, 12]
        def sample(seed):
            noise = torch.randn((1, 2), generator=torch.Generator().manual_seed(seed))
            return noise + noise @ parameter
        def coupled_loss(x):
            # Coupling across the two rows catches an incorrect per-image loss.
            return (x.mean(0) - 1).square().sum() + .1 * x.square().mean()
        direct, = torch.autograd.grad(coupled_loss(torch.cat([sample(s) for s in seeds])), parameter)
        with torch.no_grad():
            current = torch.cat([sample(s) for s in seeds])
        scaler = torch.amp.GradScaler('cpu', enabled=False)
        checks = replay_backward(current, seeds, sample, coupled_loss, scaler,
                                 lambda a, b, j: compare_features(a, b))
        torch.testing.assert_close(parameter.grad, direct)
        self.assertTrue(all(check['max_abs'] == 0 for check in checks))

    def test_nonfinite_feature_gradient_fails_before_replay(self):
        import torch
        calls = []
        with self.assertRaisesRegex(FloatingPointError, 'feature gradient'):
            replay_backward(torch.zeros(2, 1), [1, 2], lambda seed: calls.append(seed),
                            lambda value: value.sqrt().sum(), torch.amp.GradScaler('cpu', enabled=False),
                            lambda *args: {})
        self.assertEqual(calls, [])

    def test_replay_mismatch_aborts_before_any_parameter_step(self):
        import torch
        parameter = torch.nn.Parameter(torch.ones(1, 1))
        def reject(*unused):
            raise FloatingPointError('replay mismatch')
        with self.assertRaisesRegex(FloatingPointError, 'replay mismatch'):
            replay_backward(torch.zeros(2, 1), [1, 2], lambda seed: parameter,
                            lambda value: value.square().sum(), torch.amp.GradScaler('cpu', enabled=False), reject)
        self.assertEqual(float(parameter.detach()), 1.)
        self.assertIsNone(parameter.grad)


if __name__ == '__main__':
    unittest.main()
