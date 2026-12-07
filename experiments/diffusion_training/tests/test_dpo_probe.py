import math
from contextlib import contextmanager
from types import SimpleNamespace
import unittest

import torch

from distillation import dpo
from distillation.config import Config
from distillation.dpo_probe import conditioning_effects, draw_metrics, fixed_inputs, parser, validate_probe_config


class RecordingScheduler:
    config = SimpleNamespace(num_train_timesteps=1000)

    def add_noise(self, latent, noise, times):
        self.latent = latent.clone()
        return latent + noise


class FixedInputTests(unittest.TestCase):
    def test_posterior_order_scaling_and_pairwise_noise(self):
        mean = torch.arange(16, dtype=torch.float32).reshape(2, 2, 2, 2)
        std = torch.full_like(mean, 0.3)
        scheduler = RecordingScheduler()
        seed = 912
        before = torch.get_rng_state().clone()
        actual = fixed_inputs(mean, std, 1, seed, 3, 8, scheduler, device='cpu', scaling_factor=0.18215)
        rng = torch.Generator().manual_seed(seed)
        expected = ((mean + std * torch.randn(mean.shape, generator=rng)) * 0.18215)[[1, 0]]
        self.assertTrue(torch.equal(scheduler.latent, expected))
        self.assertTrue(torch.equal(actual[1][0], actual[1][1]))
        self.assertEqual(int(actual[2][0]), int(actual[2][1]))
        self.assertTrue(375 <= int(actual[2][0]) < 500)
        self.assertTrue(torch.equal(torch.get_rng_state(), before))
        repeat = fixed_inputs(mean, std, 1, seed, 3, 8, scheduler, device='cpu', scaling_factor=0.18215)
        self.assertTrue(all(torch.equal(a, b) for a, b in zip(actual, repeat)))
        other = fixed_inputs(mean, std, 1, seed + 1, 3, 8, scheduler, device='cpu', scaling_factor=0.18215)
        self.assertFalse(torch.equal(actual[1], other[1]))

    def test_every_timestep_stratum_is_covered_and_bad_posteriors_rejected(self):
        mean, std = torch.zeros(2, 1, 2, 2), torch.ones(2, 1, 2, 2)
        for index in range(8):
            _, _, times = fixed_inputs(mean, std, 0, 32 + index, index, 8, RecordingScheduler(), device='cpu')
            self.assertTrue(125 * index <= int(times[0]) < 125 * (index + 1))
        for bad in (std * -1, std * float('nan')):
            with self.assertRaises(ValueError):
                fixed_inputs(mean, bad, 0, 1, 0, 8, RecordingScheduler(), device='cpu')


class TinyStudent:
    dtype = torch.float32

    def __init__(self, adapter):
        self.adapter = torch.nn.Parameter(torch.tensor(float(adapter)))
        self.enabled = True
        self.pipe = SimpleNamespace(unet=self.predict)
        self.calls = []

    def predict(self, x, timesteps, encoder_hidden_states, return_dict):
        self.calls.append((torch.is_grad_enabled(), self.enabled, x.clone(), timesteps.clone()))
        # Negative conditioning=1, positive=2; adapter affects both branches.
        effect = self.adapter * encoder_hidden_states[:, :1, :1].reshape(-1, 1, 1, 1)
        return (x * 0.2 + (effect if self.enabled else 0),)

    @contextmanager
    def original(self):
        self.enabled = False
        try:
            yield
        finally:
            self.enabled = True


class FrozenForwardTests(unittest.TestCase):
    def test_probe_accepts_only_matched_strict_256_or_512_settings(self):
        record = {"schema_version": 3, "pairing_policy": "bank_cover"}
        for resolution in (256, 512):
            cfg = Config(student_resolution=resolution, teacher_image_policy="student_resolution",
                         precision="fp32", strict_numerics=True)
            validate_probe_config(record, cfg)
            for key, value in (("student_resolution", 384), ("teacher_image_policy", "native"),
                               ("precision", "fp16"), ("strict_numerics", False)):
                changed = Config(**{**cfg.to_dict(), key: value})
                with self.subTest(resolution=resolution, key=key), self.assertRaisesRegex(ValueError, "Probe requires"):
                    validate_probe_config(record, changed)

    def test_zero_identity_reference_invariance_and_no_gradients(self):
        student = TinyStudent(0)
        noisy = torch.tensor([1., 2.]).reshape(2, 1, 1, 1)
        target = torch.ones_like(noisy)
        times = torch.tensor([100, 100])
        condition = torch.ones(2, 1, 1)
        with torch.no_grad():
            current, reference = dpo.denoising_errors(student, noisy, times, condition, target, checkpointing=False)
            initial = draw_metrics(current, reference, 5000)
            self.assertEqual(initial['logit'], 0)
            self.assertAlmostEqual(initial['loss'], math.log(2), places=7)
            self.assertEqual(initial['implicit_accuracy'], 0.5)
            student.adapter.fill_(0.01)
            before = student.adapter.clone()
            _, next_reference = dpo.denoising_errors(student, noisy, times, condition, target, checkpointing=False)
        self.assertTrue(torch.equal(reference, next_reference))
        self.assertTrue(torch.equal(before, student.adapter))
        self.assertIsNone(student.adapter.grad)
        self.assertTrue(student.enabled)
        self.assertTrue(all(not call[0] for call in student.calls))

    def test_cfg_changes_include_unconditional_branch_and_no_training(self):
        student = TinyStudent(0.1)
        value = conditioning_effects(student, torch.zeros(2, 1, 1, 1), torch.tensor([1, 1]),
                                     torch.tensor([[[1.]], [[2.]]]), 7.5)
        self.assertAlmostEqual(value['conditional_epsilon_change_rms'], 0.2, places=6)
        self.assertAlmostEqual(value['unconditional_epsilon_change_rms'], 0.1, places=6)
        self.assertAlmostEqual(value['cfg_epsilon_change_rms'], 0.85, places=6)
        self.assertAlmostEqual(value['conditional_unconditional_change_cosine'], 1, places=6)
        self.assertIsNone(student.adapter.grad)
        self.assertTrue(student.enabled)
        self.assertTrue(all(not call[0] for call in student.calls))

    def test_default_probe_is_bounded_and_final_checkpoint_only(self):
        args = parser().parse_args(['--run', 'run', '--output', 'diagnostic'])
        self.assertEqual((args.train_prompts, args.dev_prompts, args.pairs_per_prompt, args.draws), (16, 0, 4, 8))
        self.assertIsNone(args.steps)
        self.assertFalse(args.compare_unconditional)


if __name__ == '__main__':
    unittest.main()
