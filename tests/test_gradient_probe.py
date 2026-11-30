"""CPU-only mathematical checks; no models, downloads, optimizer, or CUDA."""
import math
import unittest

import torch

from distillation.probe import (compare_features, component_feature_gradients,
                               gradient_statistics, local_metric_report,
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
