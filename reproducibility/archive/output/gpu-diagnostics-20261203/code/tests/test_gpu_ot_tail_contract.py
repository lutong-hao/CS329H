"""Exercise production sampler truncation and actual ragged OT replay on CPU."""
from types import SimpleNamespace
import unittest

import torch

from distillation.models import StudentSampler
from distillation.transport import Transport, preservation
from gpu_ot_comparison import weighted_feature_cotangents


class TinyDenoiser:
    def __init__(self, parameter):
        self.parameter = parameter

    def __call__(self, latents, timestep, **kwargs):
        return (.2 * torch.tanh(latents * self.parameter + float(timestep)*.001),)


class TinyScheduler:
    timesteps = list(range(9, -1, -1))
    init_noise_sigma = .4

    def scale_model_input(self, latents, timestep):
        return latents

    def step(self, prediction, timestep, latents, **kwargs):
        return (latents - .2 * prediction,)


class TinyVAE:
    config = SimpleNamespace(scaling_factor=1.)

    def decode(self, latents, **kwargs):
        return (latents,)


def fixture():
    parameter = torch.nn.Parameter(torch.tensor(1.3))
    sampler = object.__new__(StudentSampler)
    sampler.cfg = SimpleNamespace(activation_checkpointing=False, student_guidance=7.5)
    sampler.device = torch.device("cpu")
    sampler.dtype = torch.float32
    sampler.scheduler = TinyScheduler()
    sampler.pipe = SimpleNamespace(unet=TinyDenoiser(parameter), vae=TinyVAE())
    return sampler, parameter


class OTTailContracts(unittest.TestCase):
    def test_horizon_preserves_full_forward_but_only_tail_derivative_matches_fixed_prefix(self):
        sampler, parameter = fixture()
        noise = torch.tensor([[[[.3, .6, -.2, .8, -.5]]]])
        conditioning = torch.zeros(2, 1)
        outputs = [sampler.sample(noise, conditioning, horizon) for horizon in (0, 2, 10)]
        self.assertTrue(torch.equal(outputs[0], outputs[1]))
        self.assertTrue(torch.equal(outputs[1], outputs[2]))
        tail_gradient = torch.autograd.grad(outputs[1].sum(), parameter)[0]
        full_gradient = torch.autograd.grad(outputs[2].sum(), parameter)[0]
        self.assertGreater(float((tail_gradient-full_gradient).abs()), float(full_gradient.abs())*.5)
        prefix = sampler.freeze_prefix(noise, conditioning, 2)
        original = parameter.detach().clone()
        values = {"fixed_prefix": [], "full_forward": []}
        epsilon = .01
        for sign in (-1, 1):
            with torch.no_grad():
                parameter.copy_(original + sign*epsilon)
            values["fixed_prefix"].append(float(sampler.sample(noise, conditioning, 2, prefix=prefix).sum()))
            values["full_forward"].append(float(sampler.sample(noise, conditioning, 0).sum()))
        with torch.no_grad():
            parameter.copy_(original)
        fixed_fd = (values["fixed_prefix"][1]-values["fixed_prefix"][0])/(2*epsilon)
        full_fd = (values["full_forward"][1]-values["full_forward"][0])/(2*epsilon)
        self.assertAlmostEqual(fixed_fd, float(tail_gradient), delta=2e-5)
        self.assertAlmostEqual(full_fd, float(full_gradient), delta=2e-5)
        self.assertGreater(abs(full_fd-float(tail_gradient)), abs(full_fd)*.5)

    def test_full_ragged_feature_replay_matches_joint_truncated_ot_gradient(self):
        sampler, parameter = fixture()
        rng = torch.Generator().manual_seed(82)
        counts = [24, 32, 17, 27]
        inputs = [torch.randn(n, 1, 1, 5, generator=rng)*.4 for n in counts]
        targets = [torch.rand(n, 5, generator=rng)*.4+.4 for n in counts]
        refs = [torch.rand(n, 5, generator=rng)*.3+.3 for n in counts]
        u, _ = torch.linalg.qr(torch.randn(5, 3, generator=rng))
        geometry = {"U": u, "root": torch.eye(3).expand(4, 3, 3).clone()}
        conditioning = torch.zeros(2, 1)

        def features(noise, horizon):
            return sampler.sample(noise, conditioning, horizon).flatten(1)

        objective = Transport(.05)
        terms = []
        for i, (noise, target, reference) in enumerate(zip(inputs, targets, refs)):
            feature = features(noise, 2)
            terms.append(objective(feature[None], target[None], geometry, torch.tensor([i]))
                         + .01 * preservation(feature, reference, u))
        expected_loss = torch.stack(terms).mean()
        expected = torch.autograd.grad(expected_loss, parameter)[0]
        bank = [features(noise, 0) for noise in inputs]
        cotangents = weighted_feature_cotangents(bank, refs, targets, geometry, .01)
        self.assertEqual([len(v) for v in cotangents["total_grads"]], counts)
        self.assertAlmostEqual(cotangents["total"], float(expected_loss), delta=1e-7)
        replay = torch.zeros_like(parameter)
        for noise, cotangent in zip(inputs, cotangents["total_grads"]):
            for image_noise, v in zip(noise, cotangent):
                feature = features(image_noise[None], 2)
                replay += torch.autograd.grad(feature, parameter, grad_outputs=v[None])[0]
        torch.testing.assert_close(replay, expected, atol=2e-8, rtol=2e-5)


if __name__ == "__main__":
    unittest.main()
