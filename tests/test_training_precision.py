"""CPU regressions for scaled-gradient retries using PyTorch's real GradScaler."""
import copy
import unittest

import torch

from distillation.precision import scaled_optimizer_update


class TrainingPrecisionTests(unittest.TestCase):
    def assert_state_equal(self, actual, expected):
        if isinstance(expected, torch.Tensor):
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        elif isinstance(expected, dict):
            self.assertEqual(set(actual), set(expected))
            for key in expected:
                self.assert_state_equal(actual[key], expected[key])
        elif isinstance(expected, (list, tuple)):
            self.assertEqual(len(actual), len(expected))
            for item, reference in zip(actual, expected):
                self.assert_state_equal(item, reference)
        else:
            self.assertEqual(actual, expected)

    def test_real_fp16_backward_overflow_retries_before_clipping(self):
        # The forward loss and master parameter are float32 and finite, but the
        # cast's backward pass overflows float16 at scale 1024. This reproduces
        # the old strict-clipping failure without manually injecting infinity.
        original = torch.nn.Parameter(torch.tensor(1.0))
        old_optimizer = torch.optim.SGD([original], lr=0.1)
        old_scaler = torch.amp.GradScaler('cpu', init_scale=1024)
        old_loss = original.to(torch.float16).float() * 100
        self.assertTrue(torch.isfinite(old_loss))
        old_scaler.scale(old_loss).backward()
        old_scaler.unscale_(old_optimizer)
        with self.assertRaisesRegex(RuntimeError, 'non-finite'):
            torch.nn.utils.clip_grad_norm_([original], 1.0, error_if_nonfinite=True)
        self.assertEqual(float(original.detach()), 1.0)

        parameter = torch.nn.Parameter(torch.tensor(1.0))
        optimizer = torch.optim.SGD([parameter], lr=0.1)
        scaler = torch.amp.GradScaler('cpu', init_scale=1024)
        attempts, events = [], []

        def backward():
            loss = parameter.to(torch.float16).float() * 100
            attempts.append(float(loss.detach()))
            scaler.scale(loss).backward()
            return 'finite forward loss'

        result, grad_norm = scaled_optimizer_update(
            backward, [parameter], optimizer, scaler, torch.Generator().manual_seed(329), 1.0,
            on_retry=lambda event, result: events.append(event),
        )
        self.assertEqual(attempts, [100.0, 100.0])
        self.assertEqual(result, 'finite forward loss')
        self.assertEqual(float(grad_norm), 100.0)
        self.assertAlmostEqual(float(parameter.detach()), 0.9, places=6)
        self.assertEqual(scaler.get_scale(), 512.0)
        self.assertEqual(len(events), 1)
        self.assertEqual(events[0]['scale_before'], 1024.0)
        self.assertEqual(events[0]['scale_after'], 512.0)

    def test_overflow_preserves_optimizer_state_and_replays_all_rng_draws(self):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(2026)
            rng = torch.Generator().manual_seed(329)
            parameter = torch.nn.Parameter(torch.tensor([2.0]))
            optimizer = torch.optim.AdamW([parameter], lr=0.1, weight_decay=0.0)
            # Start with populated momentum and step state, so skipping must
            # preserve more than an empty optimizer dictionary.
            parameter.square().sum().backward()
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            before_parameter = parameter.detach().clone()
            before_state = copy.deepcopy(optimizer.state_dict())
            expected_parameter = torch.nn.Parameter(before_parameter.clone())
            expected_optimizer = torch.optim.AdamW([expected_parameter], lr=0.1, weight_decay=0.0)
            expected_optimizer.load_state_dict(copy.deepcopy(before_state))
            (expected_parameter - 1).square().sum().backward()
            expected_optimizer.step()

            scaler = torch.amp.GradScaler('cpu', init_scale=8)
            draws, retries, rng_states, global_states = [], [], [], []

            def backward():
                sample = {
                    'prompt': int(torch.randint(500, (1,), generator=rng)),
                    'teacher': torch.randperm(4, generator=rng)[:2].tolist(),
                    'noise_seeds': torch.randint(100000, (2,), generator=rng).tolist(),
                    'global_noise': torch.rand(3).tolist(),
                }
                draws.append(sample)
                rng_states.append(rng.get_state().clone())
                global_states.append(torch.get_rng_state().clone())
                loss = (parameter - 1).square().sum()
                scaler.scale(loss).backward()
                if len(draws) == 1:
                    parameter.grad.fill_(float('inf'))
                return sample

            def on_retry(event, result):
                retries.append(event)
                self.assert_state_equal(parameter.detach(), before_parameter)
                self.assert_state_equal(optimizer.state_dict(), before_state)
                self.assertEqual(result, draws[0])

            result, grad_norm = scaled_optimizer_update(
                backward, [parameter], optimizer, scaler, rng, 100.0, on_retry=on_retry,
            )
            self.assertEqual(len(draws), 2)
            self.assertEqual(draws[0], draws[1])
            self.assertEqual(result, draws[1])
            self.assert_state_equal(rng.get_state(), rng_states[0])
            self.assert_state_equal(torch.get_rng_state(), global_states[0])
            self.assertTrue(torch.isfinite(grad_norm))
            self.assert_state_equal(parameter.detach(), expected_parameter.detach())
            self.assert_state_equal(optimizer.state_dict(), expected_optimizer.state_dict())
            self.assertEqual(retries, [dict(attempt=1, scale_before=8.0, scale_after=4.0,
                                           nonfinite_tensors=1, will_retry=True)])

    def test_persistent_nonfinite_gradients_exhaust_bound_without_any_step(self):
        for bad in (float('inf'), float('nan')):
            with self.subTest(nonfinite=bad):
                parameter = torch.nn.Parameter(torch.tensor(1.0))
                optimizer = torch.optim.AdamW([parameter], lr=0.1)
                scaler = torch.amp.GradScaler('cpu', init_scale=8)
                before = copy.deepcopy(optimizer.state_dict())
                attempts, retries = [], []

                def backward():
                    attempts.append(1)
                    scaler.scale(parameter * bad).backward()
                    return len(attempts)

                with self.assertRaises(FloatingPointError):
                    scaled_optimizer_update(
                        backward, [parameter], optimizer, scaler, torch.Generator(), 1.0,
                        max_retries=2, on_retry=lambda event, result: retries.append(event),
                    )
                self.assertEqual(len(attempts), 3)
                self.assertEqual(float(parameter.detach()), 1.0)
                self.assert_state_equal(optimizer.state_dict(), before)
                self.assertEqual([event['attempt'] for event in retries], [1, 2, 3])
                self.assertEqual([event['will_retry'] for event in retries], [True, True, False])
                self.assertEqual(scaler.get_scale(), 1.0)

    def test_disabled_scaler_rejects_nonfinite_gradient_without_retry(self):
        parameter = torch.nn.Parameter(torch.tensor(1.0))
        optimizer = torch.optim.AdamW([parameter], lr=0.1)
        scaler = torch.amp.GradScaler('cpu', enabled=False)
        attempts = []

        def backward():
            attempts.append(1)
            scaler.scale(parameter * float('inf')).backward()

        with self.assertRaises(FloatingPointError):
            scaled_optimizer_update(backward, [parameter], optimizer, scaler, torch.Generator(), 1.0)
        self.assertEqual(len(attempts), 1)
        self.assertEqual(float(parameter.detach()), 1.0)
        self.assertEqual(optimizer.state, {})

    def test_finite_gradient_with_overflowing_norm_fails_before_weight_mutation(self):
        parameter = torch.nn.Parameter(torch.zeros(2))
        optimizer = torch.optim.AdamW([parameter], lr=0.1)
        scaler = torch.amp.GradScaler('cpu', init_scale=1)
        attempts = []

        def backward():
            attempts.append(1)
            scaler.scale((parameter * 2e38).sum()).backward()
            self.assertTrue(torch.isfinite(parameter.grad).all())
            self.assertTrue(torch.isinf(torch.linalg.vector_norm(parameter.grad)))

        with self.assertRaises(FloatingPointError):
            scaled_optimizer_update(backward, [parameter], optimizer, scaler, torch.Generator(), 1.0)
        self.assertEqual(len(attempts), 1)
        torch.testing.assert_close(parameter.detach(), torch.zeros(2), rtol=0, atol=0)
        self.assertEqual(optimizer.state, {})

    def test_clipping_uses_unscaled_gradient_and_steps_once(self):
        parameter = torch.nn.Parameter(torch.tensor([3.0, 4.0]))
        optimizer = torch.optim.SGD([parameter], lr=0.1)
        scaler = torch.amp.GradScaler('cpu', init_scale=128)
        attempts = []

        def backward():
            attempts.append(1)
            scaler.scale(parameter.square().sum() / 2).backward()
            return {'loss': 12.5}

        result, grad_norm = scaled_optimizer_update(
            backward, [parameter], optimizer, scaler, torch.Generator(), 1.0,
        )
        self.assertEqual(result, {'loss': 12.5})
        self.assertEqual(attempts, [1])
        self.assertEqual(float(grad_norm), 5.0)
        clipped = torch.tensor([3.0, 4.0]) / (5.0 + 1e-6)
        torch.testing.assert_close(parameter.grad, clipped)
        torch.testing.assert_close(parameter.detach(), torch.tensor([3.0, 4.0]) - 0.1 * clipped)

    def test_missing_parameter_gradients_fail(self):
        parameter = torch.nn.Parameter(torch.tensor(1.0))
        unrelated = torch.tensor(2.0, requires_grad=True)
        optimizer = torch.optim.AdamW([parameter], lr=0.1)
        scaler = torch.amp.GradScaler('cpu')

        def backward():
            scaler.scale(unrelated.square()).backward()

        with self.assertRaisesRegex(RuntimeError, 'gradient'):
            scaled_optimizer_update(backward, [parameter], optimizer, scaler, torch.Generator(), 1.0)
        self.assertEqual(float(parameter.detach()), 1.0)
        self.assertEqual(optimizer.state, {})

    def test_backward_error_propagates_without_retry(self):
        parameter = torch.nn.Parameter(torch.tensor(1.0))
        optimizer = torch.optim.AdamW([parameter], lr=0.1)
        scaler = torch.amp.GradScaler('cpu')
        attempts = []

        def backward():
            attempts.append(1)
            raise FloatingPointError('Non-finite loss before backward')

        with self.assertRaisesRegex(FloatingPointError, 'Non-finite loss before backward'):
            scaled_optimizer_update(backward, [parameter], optimizer, scaler, torch.Generator(), 1.0)
        self.assertEqual(attempts, [1])
        self.assertEqual(float(parameter.detach()), 1.0)
        self.assertEqual(optimizer.state, {})


if __name__ == '__main__':
    unittest.main()
