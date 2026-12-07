"""CPU-only mathematical checks; no models, downloads, optimizer, or CUDA."""
import math
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

import torch

from distillation.config import Config
from distillation.probe import (compare_features, component_feature_gradients,
                               gradient_statistics, local_metric_report, GradientTrace, finite_difference_check, feature_loss_checks,
                               compare_parameter_gradients, fixed_cotangent_checks,
                               gradient_alignment, module_gradient_statistics, parameter_update_statistics, verify_probe_integrity,
                               replay_parameter_gradients)
from distillation.transport import Transport, preservation


class GradientProbeTests(unittest.TestCase):
    def test_replay_matches_joint_graph_at_same_truncated_cutoff(self):
        parameter = torch.nn.Parameter(torch.arange(16).reshape(4, 4).float() / 80)
        before = parameter.detach().clone()
        seeds = [21, 91]

        def sample(seed, gradient_steps=2, original=False):
            value = torch.randn(1, 4, generator=torch.Generator().manual_seed(seed))
            # Same forward calculation whether gradients are enabled or not;
            # only the final two of five steps contribute parameter gradients.
            for step in range(5):
                context = torch.enable_grad() if step >= 5 - gradient_steps else torch.no_grad()
                with context:
                    matrix = torch.zeros_like(parameter) if original else parameter
                    value = value + .1 * torch.tanh(value @ matrix)
            return value

        reference = torch.cat([sample(seed, 0, original=True) for seed in seeds])
        first_pass = torch.cat([sample(seed, 0) for seed in seeds])
        u = torch.eye(4)[:, :2]
        geometry = {'U': u, 'root': torch.tensor([[[1., .2], [.2, .6]]])}
        target = torch.tensor([[[.3, -.2, .1, .8], [-.7, .5, .2, -.1]]])
        transport = Transport(.1)
        ids, weight = torch.tensor([0]), .3

        def losses(value):
            return {'transport': transport(value[None], target, geometry, ids),
                    'preservation': preservation(value, reference, u)}

        direct_features = torch.cat([sample(seed) for seed in seeds])
        direct_losses = losses(direct_features)
        direct_components = {name: torch.autograd.grad(value, parameter, retain_graph=True)[0]
                             for name, value in direct_losses.items()}
        direct_total = torch.autograd.grad(direct_losses['transport'] + weight * direct_losses['preservation'], parameter)[0]
        values, cotangents = component_feature_gradients(first_pass, losses)
        replayed, features, scaling = replay_parameter_gradients(
            sample, seeds, cotangents, [parameter], initial_scale=16)
        torch.testing.assert_close(features, first_pass, rtol=0, atol=0)
        for name in direct_components:
            self.assertGreater(float(direct_components[name].norm()), 0)
            self.assertAlmostEqual(values[name], float(direct_losses[name].detach()), places=6)
            torch.testing.assert_close(replayed[name][0], direct_components[name].double(), rtol=2e-5, atol=1e-7)
        torch.testing.assert_close(replayed['transport'][0] + weight * replayed['preservation'][0],
                                   direct_total.double(), rtol=2e-5, atol=1e-7)
        self.assertEqual(scaling['retries'], [])
        self.assertIsNone(parameter.grad)
        torch.testing.assert_close(parameter.detach(), before, rtol=0, atol=0)
        # This test would not justify equivalence to a full five-step gradient.
        full = torch.cat([sample(seed, 5) for seed in seeds])
        full_gradient = torch.autograd.grad(losses(full)['transport'], parameter)[0]
        self.assertGreater(float((full_gradient - direct_components['transport']).norm()), 1e-3)

    def test_real_fp16_overflow_backoff_unscales_without_parameter_mutation(self):
        parameter = torch.nn.Parameter(torch.tensor([[1.]]))
        draws = []

        def sample(seed):
            random = torch.rand(())
            draws.append((seed, float(random)))
            return parameter.half().float() + random * .01

        gradients, features, scaling = replay_parameter_gradients(
            sample, [123], {'transport': torch.tensor([[100.]])}, [parameter],
            initial_scale=1024, max_retries=2)
        self.assertEqual(scaling['loss_scale'], 512)
        self.assertEqual(len(scaling['retries']), 1)
        self.assertEqual(draws[0], draws[1])
        self.assertEqual(float(gradients['transport'][0]), 100)
        self.assertTrue(torch.isfinite(features).all())
        self.assertEqual(float(parameter.detach()), 1)
        self.assertIsNone(parameter.grad)

    def test_persistent_overflow_is_bounded_and_nonfinite_cotangent_rejected(self):
        parameter = torch.nn.Parameter(torch.tensor([[1.]]))
        attempts = []

        def sample(seed):
            attempts.append(seed)
            return parameter.half().float()

        with self.assertRaisesRegex(FloatingPointError, 'after 3 attempts'):
            replay_parameter_gradients(sample, [1], {'transport': torch.tensor([[1e7]])},
                                       [parameter], initial_scale=1, max_retries=2)
        self.assertEqual(attempts, [1, 1, 1])
        self.assertEqual(float(parameter.detach()), 1)
        self.assertIsNone(parameter.grad)
        with self.assertRaisesRegex(FloatingPointError, 'cotangent'):
            replay_parameter_gradients(sample, [1], {'transport': torch.tensor([[math.nan]])}, [parameter])
        self.assertEqual(len(attempts), 3)

    def test_closure_error_propagates_without_retry(self):
        parameter = torch.nn.Parameter(torch.tensor([[1.]]))
        attempts = []

        def sample(seed):
            attempts.append(seed)
            raise RuntimeError('bad sampler input')

        with self.assertRaisesRegex(RuntimeError, 'bad sampler input'):
            replay_parameter_gradients(sample, [1], {'transport': torch.ones(1, 1)},
                                       [parameter], initial_scale=1024, max_retries=10)
        self.assertEqual(attempts, [1])

    def test_component_norm_cosine_and_zero_gradient(self):
        stats = gradient_statistics([torch.tensor([3., 0.])], [torch.tensor([-4., 0.])], .5)
        self.assertEqual(stats['transport_norm'], 3)
        self.assertEqual(stats['raw_preservation_norm'], 4)
        self.assertEqual(stats['weighted_preservation_norm'], 2)
        self.assertEqual(stats['transport_preservation_cosine'], -1)
        self.assertEqual(stats['combined_norm_from_component_sum'], 1)
        zero = gradient_statistics([torch.zeros(2)], [torch.ones(2)], 1)
        self.assertIsNone(zero['transport_preservation_cosine'])
        self.assertIsNone(zero['weighted_preservation_to_transport_ratio'])

    def test_local_rank_and_dimension_normalization(self):
        root = torch.zeros(64, 64)
        root[0, 0], root[1, 1] = 2, 1
        report = local_metric_report(root)
        self.assertEqual(report['numerical_rank'], 2)
        self.assertEqual(report['directions_below_threshold'], 62)
        self.assertEqual(report['eigenvalues'][:2], [4., 1.])
        self.assertEqual(local_metric_report(torch.zeros_like(root))['numerical_rank'], 0)
        # With one sample per measure, debiased Sinkhorn is exactly its ground
        # cost. Confirm the real transport's /k and Euclidean /d conventions.
        x, y = torch.tensor([[[1., 2., 3., 4.]]]), torch.zeros(1, 1, 4)
        u, small_root = torch.eye(4)[:, :2], torch.diag(torch.tensor([2., 1.]))
        geometry = {'U': u, 'root': small_root[None]}
        transport = Transport(.1)
        self.assertAlmostEqual(float(transport(x, y, geometry, torch.tensor([0]))), 4., places=5)
        self.assertAlmostEqual(float(transport(x, y, geometry, torch.tensor([0]), euclidean=True)), 7.5, places=5)
        leaf = x[0].requires_grad_(True)
        drift = preservation(leaf, y[0], u)
        grad = torch.autograd.grad(drift, leaf)[0]
        self.assertEqual(float(drift.detach()), 25.)  # Complement is summed, not / (d-k).
        torch.testing.assert_close(grad @ u, torch.zeros(1, 2), rtol=0, atol=0)

    def test_stage_trace_unscales_each_component_and_does_not_change_vjp(self):
        parameter = torch.nn.Parameter(torch.tensor([[2.]], dtype=torch.float64))
        trace = GradientTrace()
        def sample(seed):
            middle = parameter * 3
            trace.record('denoise/00/output', middle)
            output = middle.square()
            trace.record('pickscore/features', output)
            return output
        gradients, _, scaling = replay_parameter_gradients(sample, [12],
            {'matching': torch.tensor([[2.]], dtype=torch.float64),
             'preservation': torch.tensor([[-1.]], dtype=torch.float64)}, [parameter], initial_scale=16, trace=trace)
        self.assertEqual(float(gradients['matching'][0]), 72.)
        self.assertEqual(float(gradients['preservation'][0]), -36.)
        stages = scaling['stage_gradients']
        self.assertEqual(stages[0]['gradients']['matching']['l2'], 24.)
        self.assertEqual(stages[0]['gradients']['preservation']['l2'], 12.)
        self.assertEqual(stages[1]['gradients']['matching']['l2'], 2.)
        self.assertEqual(trace.handles, [])
        self.assertIsNone(parameter.grad)

    def test_trace_requests_detached_prefix_adjoint_without_reconnecting_prefix(self):
        parameter = torch.nn.Parameter(torch.tensor([[2.]]))
        trace = GradientTrace()
        def sample(seed):
            prefix = (parameter.detach() * 3).requires_grad_()
            trace.record('denoise/02/input', prefix)
            result = prefix * parameter
            trace.record('features', result)
            return result
        gradients, _, metadata = replay_parameter_gradients(sample, [1], {'matching': torch.ones(1, 1)},
            [parameter], initial_scale=16, trace=trace)
        self.assertEqual(float(gradients['matching'][0]), 6.)
        self.assertEqual(metadata['stage_gradients'][0]['gradients']['matching']['l2'], 2.)
        self.assertEqual(trace.leaves, [])

    def test_trace_discards_overflow_attempt(self):
        parameter = torch.nn.Parameter(torch.ones(1, 1))
        trace = GradientTrace()
        def sample(seed):
            output = parameter.half().float()
            trace.record('stage', output)
            return output
        _, _, metadata = replay_parameter_gradients(sample, [4], {'matching': torch.tensor([[100.]])},
            [parameter], initial_scale=1024, max_retries=2, trace=trace)
        self.assertEqual(metadata['loss_scale'], 512)
        self.assertEqual(len(metadata['stage_gradients']), 1)
        self.assertEqual(metadata['stage_gradients'][0]['gradients']['matching']['l2'], 100)

    def test_finite_difference_holds_detached_prefix_and_restores_state(self):
        parameter = torch.nn.Parameter(torch.tensor(2., dtype=torch.float64))
        prefix = (parameter.detach() * 3).clone()
        objective = lambda: (prefix * parameter).square()
        analytic, = torch.autograd.grad(objective(), parameter)
        state = torch.get_rng_state().clone()
        result = finite_difference_check([parameter], [torch.ones_like(parameter)], objective, [analytic], [1e-3, 1e-4])
        for row in result['records']:
            self.assertAlmostEqual(row['central_difference'], 144., places=5)
            self.assertLess(row['relative_error'], 1e-8)
        # Recomputing the detached prefix after each perturbation would yield
        # derivative 288, inconsistent with the truncated graph's 144.
        self.assertEqual(float(parameter.detach()), 2.)
        self.assertTrue(torch.equal(state, torch.get_rng_state()))
        def fail():
            torch.rand(1)
            raise RuntimeError('closure failed')
        with self.assertRaisesRegex(RuntimeError, 'closure failed'):
            finite_difference_check([parameter], [torch.ones_like(parameter)], fail, [analytic], [.1])
        self.assertEqual(float(parameter.detach()), 2.)
        self.assertTrue(torch.equal(state, torch.get_rng_state()))

    def test_finite_difference_records_base_repeat_and_realized_perturbation(self):
        parameter = torch.nn.Parameter(torch.tensor(2., dtype=torch.float64))
        result = finite_difference_check([parameter], [torch.ones_like(parameter)],
            lambda: parameter.square(), [torch.tensor(4., dtype=torch.float64)], [.01])
        self.assertEqual(result['unperturbed_loss'], 4.)
        self.assertEqual(result['repeated_unperturbed_loss'], 4.)
        self.assertEqual(result['repeated_loss_abs_difference'], 0.)
        row = result['records'][0]
        self.assertIsNone(row['signal_to_repeat_span'])
        self.assertAlmostEqual(row['plus_displacement']['l2'], .01, places=12)
        self.assertAlmostEqual(row['minus_displacement']['signed_direction_projection'], -.01, places=12)
        self.assertEqual(row['plus_displacement']['changed_parameter_fraction'], 1.)
        self.assertLess(row['plus_displacement']['relative_displacement_error'], 1e-12)
        self.assertAlmostEqual(row['central_loss_signal_abs'], .08, places=12)

    def test_finite_difference_exposes_sub_ulp_perturbations(self):
        parameter = torch.nn.Parameter(torch.tensor(1., dtype=torch.float32))
        result = finite_difference_check([parameter], [torch.ones_like(parameter)],
            lambda: parameter.square(), [torch.tensor(2.)], [1e-12])
        row = result['records'][0]
        self.assertEqual(row['central_difference'], 0.)
        self.assertEqual(row['plus_displacement']['changed_parameter_fraction'], 0.)
        self.assertEqual(row['plus_displacement']['relative_displacement_error'], 1.)
        self.assertEqual(float(parameter.detach()), 1.)

    def test_finite_difference_exposes_repeated_forward_variation(self):
        parameter = torch.nn.Parameter(torch.tensor(2., dtype=torch.float64))
        calls = []
        def changing_forward():
            calls.append(1)
            return parameter.square() + len(calls) * .01
        result = finite_difference_check([parameter], [torch.ones_like(parameter)],
            changing_forward, [torch.tensor(4., dtype=torch.float64)], [.01])
        self.assertAlmostEqual(result['repeated_loss_abs_difference'], .01, places=12)
        self.assertIsNotNone(result['records'][0]['signal_to_repeat_span'])
        self.assertEqual(float(parameter.detach()), 2.)

    def test_feature_loss_checks_isolate_scalar_losses_and_skip_zero_gradient(self):
        features = torch.tensor([[2., 3.]], dtype=torch.float64)
        original = features.clone()
        def losses(value):
            return {'quadratic': value.square().sum(), 'zero': (value - original).square().sum()}
        _, gradients = component_feature_gradients(features, losses)
        result = feature_loss_checks(features, losses, gradients, [.001, .0001])
        self.assertEqual(result['feature_shape'], [1, 2])
        self.assertEqual(result['components']['zero']['status'], 'skipped_zero_gradient')
        self.assertEqual(result['components']['zero']['unperturbed_loss'], 0.)
        for row in result['components']['quadratic']['records']:
            self.assertLess(row['relative_error'], 1e-10)
        torch.testing.assert_close(features, original, rtol=0, atol=0)

    def test_finite_difference_and_feature_checks_reject_invalid_inputs(self):
        parameter = torch.nn.Parameter(torch.tensor([1.]))
        with self.assertRaisesRegex(ValueError, 'analytic gradient per parameter'):
            finite_difference_check([parameter], [torch.ones(1)], lambda: parameter.sum(), [], [.1])
        with self.assertRaisesRegex(FloatingPointError, 'direction'):
            finite_difference_check([parameter], [torch.tensor([math.inf])], lambda: parameter.sum(), [torch.ones(1)], [.1])
        with self.assertRaisesRegex(ValueError, 'must be scalar'):
            finite_difference_check([parameter], [torch.ones(1)], lambda: parameter, [torch.ones(1)], [.1])
        self.assertEqual(float(parameter.detach()), 1.)
        with self.assertRaisesRegex(FloatingPointError, 'feature-loss check input'):
            feature_loss_checks(torch.tensor([math.nan]), lambda value: {'loss': value.sum()}, {'loss': torch.ones(1)}, [.1])
        with self.assertRaisesRegex(FloatingPointError, 'feature-loss cotangent'):
            feature_loss_checks(torch.ones(1), lambda value: {'loss': value.sum()}, {'loss': torch.tensor([math.inf])}, [.1])
        with self.assertRaisesRegex(ValueError, 'match the feature shape'):
            feature_loss_checks(torch.ones(1), lambda value: {'loss': value.sum()}, {'loss': torch.ones(2)}, [.1])

    def test_component_comparison_reports_scale_angle_and_zero_cases(self):
        reference = {'matching': [torch.tensor([3.]), torch.tensor([4.])],
                     'zero': [torch.zeros(2)]}
        compared = {'matching': [torch.tensor([0.]), torch.tensor([5.])],
                    'zero': [torch.zeros(2)]}
        result = compare_parameter_gradients(reference, compared)
        self.assertEqual(result['matching']['reference_l2'], 5.)
        self.assertEqual(result['matching']['compared_l2'], 5.)
        self.assertAlmostEqual(result['matching']['cosine'], .8)
        self.assertAlmostEqual(result['matching']['relative_l2'], math.sqrt(10)/5)
        self.assertEqual(result['matching']['max_abs'], 3.)
        self.assertEqual(result['matching']['status'], 'severe')
        self.assertIsNone(result['zero']['cosine'])
        self.assertEqual(result['zero']['status'], 'within_tolerance')

    def test_loss_gradient_disagreement_is_separate_from_correct_generator_vjp(self):
        parameter = torch.nn.Parameter(torch.tensor([[2.]], dtype=torch.float64))
        before = parameter.detach().clone()
        def sample(seed=None):
            return parameter.square()
        base = sample().detach()
        def losses(features):
            # The deliberately detached term changes the scalar forward but
            # excludes its derivative. This models an incorrect/surrogate loss
            # backward without placing any error in the generator derivative.
            return {'surrogate': (features.square() + features.detach().square()).sum(),
                    'zero': (features - base).square().sum()}
        _, cotangents = component_feature_gradients(base, losses)
        parameter_grads, _, _ = replay_parameter_gradients(sample, [4], cotangents, [parameter])
        feature_report = feature_loss_checks(base, losses, cotangents, [.001, .0001])
        sampler_report = fixed_cotangent_checks([parameter], sample, base, cotangents, parameter_grads, [.001, .0001])
        for row in feature_report['components']['surrogate']['records']:
            self.assertAlmostEqual(row['relative_error'], .5, places=7)
        for row in sampler_report['components']['surrogate']['records']:
            self.assertLess(row['relative_error'], 1e-10)
        self.assertEqual(sampler_report['components']['surrogate']['unperturbed_loss'], 0.)
        self.assertEqual(sampler_report['components']['zero']['status'], 'skipped_zero_parameter_gradient')
        torch.testing.assert_close(parameter.detach(), before, rtol=0, atol=0)
        self.assertIsNone(parameter.grad)

    def test_fixed_cotangent_check_restores_parameters_and_rng_on_failure(self):
        parameter = torch.nn.Parameter(torch.tensor([[2.]], dtype=torch.float64))
        before = parameter.detach().clone()
        rng = torch.get_rng_state().clone()
        def sample():
            torch.rand(())
            if float(parameter.detach()) > 2:
                raise RuntimeError('perturbed sampler failed')
            return parameter.square()
        with self.assertRaisesRegex(RuntimeError, 'perturbed sampler failed'):
            fixed_cotangent_checks([parameter], sample, torch.tensor([[4.]], dtype=torch.float64),
                {'loss': torch.ones(1, 1, dtype=torch.float64)},
                {'loss': [torch.full_like(parameter, 4.)]}, [.001])
        torch.testing.assert_close(parameter.detach(), before, rtol=0, atol=0)
        self.assertTrue(torch.equal(torch.get_rng_state(), rng))
        self.assertIsNone(parameter.grad)

    def test_fixed_cotangent_check_rejects_changed_feature_shape(self):
        parameter = torch.nn.Parameter(torch.ones(1, 1, dtype=torch.float64))
        with self.assertRaisesRegex(ValueError, 'feature shapes differ'):
            fixed_cotangent_checks([parameter], lambda: parameter.expand(1, 2),
                torch.ones(1, 1, dtype=torch.float64), {'loss': torch.ones(1, 1, dtype=torch.float64)},
                {'loss': [torch.ones_like(parameter)]}, [.001])
        self.assertEqual(float(parameter.detach()), 1.)

    def test_actual_update_direction_and_module_geometry(self):
        parameters = [torch.nn.Parameter(torch.tensor([1., 2.])), torch.nn.Parameter(torch.tensor([3.]))]
        before = [p.detach().clone() for p in parameters]
        gradients = {'matching': [torch.tensor([1., 0.]), torch.tensor([2.])],
                     'negative_reward': [torch.tensor([-1., 0.]), torch.tensor([-2.])]}
        with torch.no_grad():
            parameters[0].add_(torch.tensor([.5, 0.]))
            parameters[1].add_(1.)
        result = parameter_update_statistics(before, parameters, gradients)
        self.assertAlmostEqual(result['l2'], math.sqrt(1.25))
        self.assertEqual(result['first_order_loss_changes']['matching'], 2.5)
        self.assertEqual(result['first_order_loss_changes']['negative_reward'], -2.5)
        stats = module_gradient_statistics(['layer.to_q.lora_A.default.weight', 'layer.to_q.lora_B.default.weight'], gradients)
        self.assertEqual(list(stats), ['layer.to_q'])
        self.assertAlmostEqual(stats['layer.to_q']['cosines']['matching__negative_reward'], -1.)
        self.assertEqual(gradient_alignment({'zero': [torch.zeros(2)], 'one': [torch.ones(2)]})['cosines']['zero__one'], None)

    def test_probe_receipts_allow_legacy_and_reject_modified_frozen_inputs(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            checkpoint = root / 'checkpoint'; checkpoint.mkdir()
            cfg = Config(teacher_source='cached_comparisons')
            status = verify_probe_integrity(root, checkpoint, cfg)
            self.assertTrue(status['legacy_unverified'])
            self.assertFalse(status['geometry_receipt_verified'])
            for directory, receipt_name, names in (
                (root, 'geometry-integrity.json', ('geometry.pt', 'comparison-features.pt', 'data/comparisons.jsonl')),
                (checkpoint, 'checkpoint-integrity.json', ('pytorch_lora_weights.safetensors', 'training-state.pt', 'config.json')),
            ):
                hashes = {}
                for name in names:
                    path = directory / name
                    path.parent.mkdir(parents=True, exist_ok=True)
                    path.write_bytes(name.encode())
                    hashes[name] = hashlib.sha256(path.read_bytes()).hexdigest()
                (directory / receipt_name).write_text(json.dumps({'sha256': hashes}))
            status = verify_probe_integrity(root, checkpoint, cfg)
            self.assertFalse(status['legacy_unverified'])
            self.assertTrue(status['checkpoint_receipt_verified'])
            (root / 'data/comparisons.jsonl').write_bytes(b'changed manifest')
            with self.assertRaisesRegex(ValueError, 'changed: data/comparisons.jsonl'):
                verify_probe_integrity(root, checkpoint, cfg)

    def test_balanced_probe_requires_geometry_receipt(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            checkpoint = root/'checkpoint'; checkpoint.mkdir()
            cfg = Config(teacher_source='cached_comparisons', geometry_anchors='balanced')
            with self.assertRaisesRegex(ValueError, 'Missing required integrity receipt'):
                verify_probe_integrity(root, checkpoint, cfg)

    def test_feature_comparison_thresholds_and_nonfinite_rejection(self):
        reference = torch.ones(2, 4)
        self.assertEqual(compare_features(reference, reference)['status'], 'within_tolerance')
        self.assertEqual(compare_features(reference, reference + .002)['status'], 'warning')
        self.assertEqual(compare_features(reference, reference + .02)['status'], 'severe')
        # Tiny absolute differences do not fail merely because the reference is zero.
        self.assertEqual(compare_features(reference * 0, reference * 1e-8)['status'], 'within_tolerance')
        with self.assertRaisesRegex(FloatingPointError, 'features'):
            compare_features(reference, reference * math.nan)


if __name__ == '__main__':
    unittest.main()
