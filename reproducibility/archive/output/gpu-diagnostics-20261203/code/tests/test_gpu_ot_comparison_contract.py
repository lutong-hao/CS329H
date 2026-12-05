"""CPU checks of the actual ragged OT pilot helpers, with no model downloads."""
import copy
import unittest

import torch

from distillation.transport import Transport, preservation
from gpu_ot_comparison import balanced_anchor_weights, restore, snapshot, weighted_feature_cotangents


class TinyAdapter(torch.nn.Module):
    def __init__(self):
        super().__init__()
        rng = torch.Generator().manual_seed(82)
        self.base = torch.nn.Parameter(torch.randn(4, 5, generator=rng, dtype=torch.float64),
                                       requires_grad=False)
        self.a = torch.nn.Parameter(torch.randn(4, 2, generator=rng, dtype=torch.float64) * .1)
        self.b = torch.nn.Parameter(torch.randn(2, 5, generator=rng, dtype=torch.float64) * .1)

    def forward(self, x):
        return torch.tanh(x @ self.base + (x @ self.a) @ self.b)

    def trainable(self):
        return [self.a, self.b]


def fixture():
    rng = torch.Generator().manual_seed(61)
    counts = (17, 23, 31, 32)
    inputs = [torch.randn(n, 4, generator=rng, dtype=torch.float64) for n in counts]
    targets = [torch.randn(n, 5, generator=rng, dtype=torch.float64) for n in counts]
    refs = [torch.randn(n, 5, generator=rng, dtype=torch.float64) * .3 for n in counts]
    u, _ = torch.linalg.qr(torch.randn(5, 3, generator=rng, dtype=torch.float64))
    roots = []
    for _ in counts:
        q, _ = torch.linalg.qr(torch.randn(3, 3, generator=rng, dtype=torch.float64))
        roots.append((q * torch.tensor([1., .4, .05])) @ q.T)
    return inputs, targets, refs, {"U": u, "root": torch.stack(roots)}


def direct_objective(model, inputs, targets, refs, geometry, weight):
    objective = Transport(.05)
    terms = []
    for i, (x, target, reference) in enumerate(zip(inputs, targets, refs)):
        features = model(x)
        terms.append(objective(features[None], target[None], geometry, torch.tensor([i]))
                     + weight * preservation(features, reference, geometry["U"]))
    return torch.stack(terms).mean()


def assert_nested_equal(test, first, second):
    if isinstance(first, torch.Tensor):
        test.assertTrue(torch.equal(first, second))
    elif isinstance(first, dict):
        test.assertEqual(first.keys(), second.keys())
        for key in first:
            assert_nested_equal(test, first[key], second[key])
    elif isinstance(first, (list, tuple)):
        test.assertEqual(len(first), len(second))
        for a, b in zip(first, second):
            assert_nested_equal(test, a, b)
    else:
        test.assertEqual(first, second)


class OTRaggedReplayContractTests(unittest.TestCase):
    def test_ragged_geometry_weights_have_exact_source_mass_at_float64_tolerance(self):
        # Production geometry validates total mass with atol=1e-12. Float32
        # construction fails this check for most real ragged bank counts.
        from distillation.comparisons import _anchor_weights
        for count in range(17, 33):
            with self.subTest(teacher_count=count):
                weights = balanced_anchor_weights(count)
                self.assertEqual(weights.dtype, torch.float64)
                self.assertEqual(weights.shape, (64,))
                self.assertAlmostEqual(float(weights[:count].sum()), .5, places=14)
                self.assertAlmostEqual(float(weights[count:].sum()), .5, places=14)
                _anchor_weights(weights[None].numpy(), (1, 64))

    def test_ragged_replay_equals_joint_four_prompt_gradient(self):
        model = TinyAdapter()
        inputs, targets, refs, geometry = fixture()
        params = model.trainable()
        expected_loss = direct_objective(model, inputs, targets, refs, geometry, .01)
        expected = torch.autograd.grad(expected_loss, params)
        xs = [model(x).detach() for x in inputs]
        result = weighted_feature_cotangents(xs, refs, targets, geometry, .01)
        self.assertEqual([len(g) for g in result["total_grads"]], [17, 23, 31, 32])
        self.assertAlmostEqual(result["total"], float(expected_loss), places=10)
        actual = [torch.zeros_like(p) for p in params]
        # Replay exactly one image at a time, without further prompt/image scaling.
        for x, cotangents in zip(inputs, result["total_grads"]):
            for image, cotangent in zip(x, cotangents):
                feature = model(image[None])
                contribution = torch.autograd.grad((feature * cotangent[None]).sum(), params)
                for total, value in zip(actual, contribution):
                    total.add_(value)
        for a, b in zip(actual, expected):
            torch.testing.assert_close(a, b, rtol=1e-10, atol=1e-11)

    def test_shared_component_gradients_equal_each_lambda_objective(self):
        model = TinyAdapter()
        inputs, targets, refs, geometry = fixture()
        xs = [model(x).detach() for x in inputs]
        shared = weighted_feature_cotangents(xs, refs, targets, geometry, 0.)
        for weight in (0., .001, .01):
            result = weighted_feature_cotangents(xs, refs, targets, geometry, weight)
            expected = torch.autograd.grad(direct_objective(model, inputs, targets, refs, geometry, weight),
                                           model.trainable())
            actual = [torch.zeros_like(p) for p in model.trainable()]
            for x, gt, gp, total in zip(inputs, shared["transport_grads"],
                                       shared["preservation_grads"], result["total_grads"]):
                combined = gt + weight * gp
                torch.testing.assert_close(combined, total, rtol=1e-12, atol=1e-12)
                gradient = torch.autograd.grad((model(x) * combined).sum(), model.trainable())
                for accumulator, value in zip(actual, gradient):
                    accumulator.add_(value)
            for a, b in zip(actual, expected):
                torch.testing.assert_close(a, b, rtol=1e-10, atol=1e-11)

    def test_zero_drift_has_zero_preservation_gradient_for_common_first_step(self):
        model = TinyAdapter()
        inputs, targets, _, geometry = fixture()
        xs = [model(x).detach() for x in inputs]
        first = weighted_feature_cotangents(xs, xs, targets, geometry, 0.)
        for weight in (.001, .01):
            result = weighted_feature_cotangents(xs, xs, targets, geometry, weight)
            self.assertEqual(result["preservation"], 0.)
            for pg, tg, expected in zip(result["preservation_grads"], result["total_grads"], first["total_grads"]):
                self.assertEqual(int(torch.count_nonzero(pg)), 0)
                torch.testing.assert_close(tg, expected, rtol=0, atol=0)

    def test_snapshot_restore_reproduces_adam_branch_without_mutating_frozen_base(self):
        model = TinyAdapter()
        params = model.trainable()
        frozen = model.base.detach().clone()
        optimizer = torch.optim.AdamW(params, lr=1e-3, weight_decay=0.)

        def step(scale):
            optimizer.zero_grad(set_to_none=True)
            for p in params:
                p.grad = scale * (p.detach().square() + .3)
            torch.nn.utils.clip_grad_norm_(params, 1.)
            optimizer.step()

        step(1.)  # Shared first update: moments and Adam step are already nonzero.
        shared = snapshot(params, optimizer)
        step(2.)
        expected_params = [p.detach().clone() for p in params]
        expected_optimizer = copy.deepcopy(optimizer.state_dict())
        step(9.)  # Deliberately contaminate both parameters and optimizer moments.
        for _ in range(2):
            restore(params, optimizer, shared)
            step(2.)
            for p, expected in zip(params, expected_params):
                self.assertTrue(torch.equal(p, expected))
            assert_nested_equal(self, optimizer.state_dict(), expected_optimizer)
            self.assertTrue(torch.equal(model.base, frozen))
            self.assertFalse(model.base.requires_grad)
            self.assertIsNone(model.base.grad)


if __name__ == "__main__":
    unittest.main()
