"""CPU-only source-contract, scheduling, objective and replay correctness tests."""
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import random
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from distillation.config import Config, protocol
from distillation.controlled_diagnostic import (fixed_plan, objective_value, parser,
    replay_backward, scheduled_prompt, source_inputs, validate_args, adapter_sha256, run,
    frozen_update_features, actual_update_scale_checks)


class ControlledDiagnosticTests(unittest.TestCase):
    def test_help_requires_no_third_party_packages(self):
        result = subprocess.run([sys.executable, '-S', '-m', 'distillation.controlled_diagnostic', '--help'],
                                capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn('--preservation-weight', result.stdout)
        self.assertIn('--strict-numerics', result.stdout)
        self.assertIn('--check-frozen-update', result.stdout)
        self.assertIn('--update-scales', result.stdout)

    def test_actual_update_scales_reveal_curvature_and_preserve_state(self):
        import copy
        import torch
        parameter = torch.nn.Parameter(torch.tensor(2., dtype=torch.float64))
        before = [parameter.detach().clone()]
        optimizer = torch.optim.AdamW([parameter], lr=1., betas=(0., 0.), eps=0., weight_decay=0.)
        parameter.grad = torch.tensor(-4., dtype=parameter.dtype)
        optimizer.step()
        self.assertEqual(float(parameter.detach()), 3.)
        parameter.grad.fill_(99.)
        optimizer_before = copy.deepcopy(optimizer.state_dict())
        torch_rng, python_rng = torch.random.get_rng_state().clone(), random.getstate()
        observations = []
        def measure():
            observations.append((float(torch.rand(())), random.random()))
            return {'objective': float(parameter.detach().square())}
        result = actual_update_scale_checks([parameter], before, measure,
            {'objective': 4.}, {'objective': 9.}, {'objective': 4.}, [1., .5, .25, .1])
        self.assertEqual(len(observations), 3)  # alpha=1 reuses the cached forward
        self.assertTrue(all(item == observations[0] for item in observations))
        for record in result['records']:
            alpha = record['scale']
            self.assertAlmostEqual(record['changes']['objective'], 4 * alpha + alpha**2)
            self.assertAlmostEqual(record['first_order_loss_changes']['objective'], 4 * alpha)
            self.assertAlmostEqual(record['linearization_residuals']['objective'], alpha**2)
            self.assertAlmostEqual(record['parameter_displacement']['stored_l2'], alpha)
            self.assertEqual(record['reused_post_update_metrics'], alpha == 1)
        self.assertEqual(float(parameter.detach()), 3.)
        self.assertEqual(float(parameter.grad), 99.)
        self.assertTrue(torch.equal(torch.random.get_rng_state(), torch_rng))
        self.assertEqual(random.getstate(), python_rng)
        after = optimizer.state_dict()
        self.assertEqual(after['param_groups'], optimizer_before['param_groups'])
        for name, value in after['state'][0].items():
            torch.testing.assert_close(value, optimizer_before['state'][0][name], rtol=0, atol=0)

    def test_actual_update_scale_failure_restores_exact_parameters_and_rng(self):
        import torch
        parameter = torch.nn.Parameter(torch.tensor([1.1234567, -3.9876543]))
        saved = parameter.detach().clone()
        parameter.grad = torch.tensor([7., 8.])
        before = [saved.double() - .01]
        torch_rng, python_rng = torch.random.get_rng_state().clone(), random.getstate()
        def fail():
            torch.rand(3)
            random.random()
            self.assertFalse(torch.equal(parameter.detach(), saved))
            raise RuntimeError('forward failed')
        with self.assertRaisesRegex(RuntimeError, 'forward failed'):
            actual_update_scale_checks([parameter], before, fail,
                {'objective': 0.}, {'objective': 1.}, {'objective': 1.}, [.5])
        self.assertTrue(torch.equal(parameter.detach(), saved))
        self.assertTrue(torch.equal(parameter.grad, torch.tensor([7., 8.])))
        self.assertTrue(torch.equal(torch.random.get_rng_state(), torch_rng))
        self.assertEqual(random.getstate(), python_rng)

    def test_actual_update_scales_report_rounding_and_zero_displacement(self):
        import torch
        before = torch.tensor(1., dtype=torch.float32)
        parameter = torch.nn.Parameter(torch.nextafter(before, torch.tensor(2.)))
        post = parameter.detach().clone()
        result = actual_update_scale_checks([parameter], [before], lambda: {'objective': float(parameter.detach())},
            {'objective': 1.}, {'objective': float(post)}, {'objective': float(post - before)}, [.1, 1.])
        rounding = result['records'][0]['parameter_displacement']
        self.assertGreater(rounding['intended_l2'], 0)
        self.assertEqual(rounding['stored_l2'], 0)
        self.assertEqual(rounding['rounding_relative_l2'], 1)
        self.assertEqual(rounding['changed_elements'], 0)
        self.assertEqual(result['records'][1]['parameter_displacement']['rounding_relative_l2'], 0)
        self.assertTrue(torch.equal(parameter.detach(), post))
        zero = actual_update_scale_checks([parameter], [post], lambda: {'objective': float(post)},
            {'objective': float(post)}, {'objective': float(post)}, {'objective': 0.}, [.5])
        self.assertEqual(zero['records'][0]['parameter_displacement']['rounding_relative_l2'], 0)
        self.assertIsNone(zero['records'][0]['parameter_displacement']['stored_to_intended_norm_ratio'])

    def test_update_scales_validate_bounds_uniqueness_and_frozen_prefix_requirement(self):
        with tempfile.TemporaryDirectory() as temp:
            base = ['--source', str(Path(temp) / 'source'), '--output', str(Path(temp) / 'fresh')]
            request = parser().parse_args(base + ['--update-scales', '1', '.5'])
            with self.assertRaisesRegex(ValueError, 'requires --check-frozen-update'):
                validate_args(request)
            request.check_frozen_update = True
            validate_args(request)
            for invalid in ([], [0], [-1], [1.01], [float('inf')], [float('nan')], [.5, .5]):
                with self.subTest(scales=invalid):
                    request.update_scales = invalid
                    with self.assertRaisesRegex(ValueError, 'distinct, positive finite'):
                        validate_args(request)
            self.assertFalse(request.output.exists())

    def test_frozen_update_forward_holds_prefix_and_preserves_parameter_grads(self):
        import torch
        parameter = torch.nn.Parameter(torch.tensor(2.))
        parameter.grad = torch.tensor(99.)
        class Student:
            def noise(self, seed):
                return torch.tensor([[float(seed)]])
            def sample(self, noise, conditioning, gradient_steps, prefix=None):
                if prefix is None:
                    prefix = (parameter * noise).detach()
                # Mirror production's explicit grad enable inside the sampler.
                with torch.enable_grad():
                    return parameter * prefix + noise
        student = Student()
        encoder = SimpleNamespace(encode_images=lambda image: image)
        prefixes = {seed: (parameter * student.noise(seed)).detach().clone() for seed in (1, 2)}
        before = frozen_update_features(student, encoder, None, [1, 2], 1, prefixes)
        torch.testing.assert_close(before, torch.tensor([[5.], [10.]]))
        with torch.no_grad():
            parameter.fill_(3.)
        after = frozen_update_features(student, encoder, None, [1, 2], 1, prefixes)
        torch.testing.assert_close(after, torch.tensor([[7.], [14.]]))
        full = torch.cat([student.sample(student.noise(seed), None, 1) for seed in (1, 2)])
        torch.testing.assert_close(full, torch.tensor([[10.], [20.]]))
        self.assertFalse(before.requires_grad)
        self.assertFalse(after.requires_grad)
        self.assertEqual(float(parameter.grad), 99.)
        self.assertEqual(float(parameter.detach()), 3.)
        torch.testing.assert_close(prefixes[1], torch.tensor([[2.]]))
        with self.assertRaisesRegex(ValueError, 'each selected noise seed'):
            frozen_update_features(student, encoder, None, [1, 2], 1, {1: prefixes[1]})
        with self.assertRaisesRegex(ValueError, 'must be detached'):
            frozen_update_features(student, encoder, None, [1, 2], 1,
                {1: prefixes[1].clone().requires_grad_(), 2: prefixes[2]})

    def test_strict_numerics_wraps_runner_before_gpu_work(self):
        from distillation.numerics import numerics_settings
        before = numerics_settings()
        args = SimpleNamespace(strict_numerics=True)
        def runner(actual_args, policy):
            self.assertIs(actual_args, args)
            self.assertTrue(policy['enabled'])
            self.assertEqual(numerics_settings()['float32_matmul_precision'], 'highest')
            self.assertEqual(numerics_settings()['sdpa_backends'], {
                'math': True, 'flash': False, 'efficient': False, 'cudnn': False})
            self.assertEqual(policy['effective'], numerics_settings())
            return {'status': 'stubbed_before_cuda_work'}
        with patch('distillation.controlled_diagnostic._run', side_effect=runner):
            self.assertEqual(run(args), {'status': 'stubbed_before_cuda_work'})
        self.assertEqual(numerics_settings(), before)

    def test_runner_error_restores_numerical_policy_and_default_is_opt_in(self):
        from distillation.numerics import numerics_settings
        before = numerics_settings()
        def failing_runner(args, policy):
            self.assertTrue(policy['enabled'])
            raise RuntimeError('controlled failure')
        with patch('distillation.controlled_diagnostic._run', side_effect=failing_runner):
            with self.assertRaisesRegex(RuntimeError, 'controlled failure'):
                run(SimpleNamespace(strict_numerics=True))
        self.assertEqual(numerics_settings(), before)
        def disabled_runner(args, policy):
            self.assertFalse(policy['enabled'])
            self.assertEqual(numerics_settings(), before)
        with patch('distillation.controlled_diagnostic._run', side_effect=disabled_runner):
            run(SimpleNamespace())
        self.assertEqual(numerics_settings(), before)

    def test_adapter_hash_is_order_independent_and_tracks_tensor_identity(self):
        import torch
        first = {'a': torch.tensor([[1., 2.]], dtype=torch.float32),
                 'b': torch.tensor([3.], dtype=torch.float32)}
        expected = adapter_sha256(first)
        self.assertEqual(adapter_sha256({'b': first['b'].clone(), 'a': first['a'].clone()}), expected)
        self.assertNotEqual(adapter_sha256({**first, 'a': first['a'] + .01}), expected)
        self.assertNotEqual(adapter_sha256({**first, 'a': first['a'].double()}), expected)
        self.assertNotEqual(adapter_sha256({**first, 'a': first['a'].reshape(2, 1)}), expected)
        self.assertNotEqual(adapter_sha256({'renamed': first['a'], 'b': first['b']}), expected)
        # Raw-byte hashing must also support the non-NumPy bfloat16 dtype.
        self.assertEqual(adapter_sha256({'scalar': torch.tensor(1., dtype=torch.bfloat16)}),
                         adapter_sha256({'scalar': torch.tensor(1., dtype=torch.bfloat16)}))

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

    def test_four_sample_comparison_keeps_first_two_noises_identical(self):
        small = fixed_plan(500, 4, 329, student_samples=2, teacher_samples=2)
        large = fixed_plan(500, 4, 329, student_samples=4, teacher_samples=4)
        for left, right in zip(small, large):
            self.assertEqual(left['prompt_id'], right['prompt_id'])
            self.assertEqual(left['student_seeds'], right['student_seeds'][:2])
            self.assertEqual(right['teacher_indices'], [0, 1, 2, 3])
        with self.assertRaises(ValueError):
            fixed_plan(500, 4, 329, student_samples=1)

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

    def test_report_records_single_prompt_updates_when_source_accumulates_eight(self):
        with tempfile.TemporaryDirectory() as temp:
            source, output = Path(temp) / 'source', Path(temp) / 'diagnostic'
            source.mkdir()
            cfg, _, _ = self.make_source(source)
            cfg.accumulation_steps = 8
            (source / 'train-config.json').write_text(json.dumps(cfg.to_dict()))
            request = parser().parse_args(['--source', str(source), '--output', str(output)])
            # Stop before loading model weights: the report must describe the
            # diagnostic's actual batch, not inherit the training batch size.
            with patch('distillation.models.require_cuda', side_effect=RuntimeError('stop before models')):
                with self.assertRaisesRegex(RuntimeError, 'stop before models'):
                    run(request)
            report = json.loads((output / 'report.json').read_text())
            self.assertEqual(report['configuration']['accumulation_steps'], 1)
            self.assertEqual(json.loads((source / 'train-config.json').read_text())['accumulation_steps'], 8)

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

    def test_source_geometry_receipt_and_explicit_legacy_status(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            self.make_source(root)
            _, _, hashes, status = source_inputs(root, return_integrity=True)
            self.assertTrue(status['legacy_unverified'])
            self.assertFalse(status['geometry_receipt_verified'])
            self.assertEqual(len(hashes), 5)
            (root / 'comparison-features.pt').write_bytes(b'frozen feature bank')
            names = ('geometry.pt', 'comparison-features.pt', 'data/comparisons.jsonl')
            receipt = {'sha256': {name: hashlib.sha256((root / name).read_bytes()).hexdigest() for name in names}}
            (root / 'geometry-integrity.json').write_text(json.dumps(receipt))
            _, _, hashes, status = source_inputs(root, return_integrity=True)
            self.assertFalse(status['legacy_unverified'])
            self.assertTrue(status['geometry_receipt_verified'])
            self.assertIn('comparison-features.pt', hashes)
            self.assertIn('geometry-integrity.json', hashes)
            (root / 'comparison-features.pt').write_bytes(b'tampered feature bank')
            with self.assertRaisesRegex(ValueError, 'changed: comparison-features.pt'):
                source_inputs(root)

    def test_source_rejects_incomplete_geometry_receipt(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            self.make_source(root)
            receipt = {'sha256': {'geometry.pt': hashlib.sha256((root / 'geometry.pt').read_bytes()).hexdigest()}}
            (root / 'geometry-integrity.json').write_text(json.dumps(receipt))
            with self.assertRaisesRegex(ValueError, 'Incomplete integrity receipt'):
                source_inputs(root)

    def test_balanced_source_requires_receipt(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            cfg, prompts, _ = self.make_source(root)
            cfg.geometry_anchors = 'balanced'
            (root/'train-config.json').write_text(json.dumps(cfg.to_dict()))
            (root/'protocol.json').write_text(json.dumps(protocol(cfg, prompts)))
            with self.assertRaisesRegex(ValueError, 'Missing required integrity receipt'):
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
