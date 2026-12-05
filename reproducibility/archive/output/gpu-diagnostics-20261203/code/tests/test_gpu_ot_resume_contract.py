"""CPU contracts for resuming the interrupted OT arm from a serialized Adam state."""
import copy
import io
import unittest

import torch

from gpu_ot_comparison import snapshot
from gpu_ot_resume import restore_validated, validate_adam_step


def make_trainables():
    rng = torch.Generator().manual_seed(329)
    return [torch.nn.Parameter(torch.randn(3, 2, generator=rng)),
            torch.nn.Parameter(torch.zeros(2, 4))]


def make_optimizer(params):
    return torch.optim.AdamW(params, lr=1e-5, weight_decay=0)


def update(params, optimizer, index):
    optimizer.zero_grad(set_to_none=True)
    for offset, p in enumerate(params):
        p.grad = (p.detach().sin() + .07 * (offset+index)) * (100 + index)
    torch.nn.utils.clip_grad_norm_(params, 1.)
    optimizer.step()


def assert_equal(test, a, b):
    if isinstance(a, torch.Tensor):
        test.assertTrue(torch.equal(a, b))
    elif isinstance(a, dict):
        test.assertEqual(a.keys(), b.keys())
        for key in a:
            assert_equal(test, a[key], b[key])
    elif isinstance(a, (list, tuple)):
        test.assertEqual(len(a), len(b))
        for x, y in zip(a, b):
            assert_equal(test, x, y)
    else:
        test.assertEqual(a, b)


class OTResumeContracts(unittest.TestCase):
    def state_after_two(self):
        params = make_trainables()
        optimizer = make_optimizer(params)
        update(params, optimizer, 1)
        update(params, optimizer, 2)
        return params, optimizer, snapshot(params, optimizer)

    def test_serialized_resume_reproduces_uninterrupted_third_update_exactly(self):
        params, optimizer, state = self.state_after_two()
        buffer = io.BytesIO()
        torch.save(state, buffer)
        buffer.seek(0)
        serialized = torch.load(buffer, weights_only=True, map_location="cpu")
        update(params, optimizer, 3)
        expected = snapshot(params, optimizer)
        fresh = make_trainables()
        fresh_optimizer = make_optimizer(fresh)
        result = restore_validated(fresh, fresh_optimizer, serialized, expected_step=2)
        self.assertEqual(result, {"parameters_with_state": 2, "step": 2})
        assert_equal(self, snapshot(fresh, fresh_optimizer), serialized)
        update(fresh, fresh_optimizer, 3)
        assert_equal(self, snapshot(fresh, fresh_optimizer), expected)
        validate_adam_step(fresh, fresh_optimizer, expected_step=3)
        # The checkpoint remains reusable; restoring and continuing does not
        # alias or mutate the CPU snapshot moments.
        assert_equal(self, serialized, state)

    def test_rejects_wrong_step_missing_state_and_changed_parameter_order(self):
        params, optimizer, state = self.state_after_two()
        with self.assertRaisesRegex(ValueError, "counter"):
            validate_adam_step(params, optimizer, expected_step=1)
        with self.assertRaisesRegex(ValueError, "order"):
            validate_adam_step(list(reversed(params)), optimizer, expected_step=2)
        broken = copy.deepcopy(state)
        del broken["optimizer"]["state"][0]
        with self.assertRaisesRegex(ValueError, "cover"):
            restore_validated(params, optimizer, broken, expected_step=2)

    def test_rejects_broadcastable_parameter_shape_before_copy(self):
        params, optimizer, state = self.state_after_two()
        original = [p.detach().clone() for p in params]
        state["parameters"][0] = state["parameters"][0][:1]
        with self.assertRaisesRegex(ValueError, "shape/dtype"):
            restore_validated(params, optimizer, state, expected_step=2)
        for actual, expected in zip(params, original):
            self.assertTrue(torch.equal(actual, expected))

    def test_rejects_nonfinite_moments_and_malformed_moment_shape(self):
        params, optimizer, state = self.state_after_two()
        bad = copy.deepcopy(state)
        bad["optimizer"]["state"][0]["exp_avg"][0, 0] = float("nan")
        with self.assertRaisesRegex(ValueError, "Non-finite"):
            restore_validated(params, optimizer, bad, expected_step=2)
        bad = copy.deepcopy(state)
        bad["optimizer"]["state"][0]["exp_avg_sq"] = torch.ones(1)
        with self.assertRaisesRegex(ValueError, "shape/dtype"):
            restore_validated(params, optimizer, bad, expected_step=2)


if __name__ == "__main__":
    unittest.main()
