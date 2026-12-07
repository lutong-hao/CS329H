"""Real tiny DDIM/UNet/VAE checks, without model downloads or CUDA."""
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
from diffusers import AutoencoderKL, DDIMScheduler, StableDiffusionPipeline, UNet2DConditionModel
from diffusers.utils import convert_state_dict_to_diffusers
from peft import LoraConfig, get_peft_model_state_dict

from distillation.models import PickScoreFeatures, StudentSampler
from distillation.sample import checkpoint_roundtrip, paired_images


def tiny_student():
    unet = UNet2DConditionModel(
        sample_size=8, in_channels=4, out_channels=4, layers_per_block=1,
        block_out_channels=(16, 32), norm_num_groups=8,
        down_block_types=("DownBlock2D", "CrossAttnDownBlock2D"),
        up_block_types=("CrossAttnUpBlock2D", "UpBlock2D"),
        cross_attention_dim=8, attention_head_dim=4,
    ).eval().requires_grad_(False)
    unet.add_adapter(LoraConfig(r=2, lora_alpha=2, init_lora_weights=False,
                               target_modules=["to_q", "to_k", "to_v", "to_out.0"]))
    vae = AutoencoderKL(in_channels=3, out_channels=3, latent_channels=4,
                       block_out_channels=(16, 16), norm_num_groups=8,
                       down_block_types=("DownEncoderBlock2D", "DownEncoderBlock2D"),
                       up_block_types=("UpDecoderBlock2D", "UpDecoderBlock2D"),
                       sample_size=16).eval().requires_grad_(False)
    scheduler = DDIMScheduler(num_train_timesteps=12, steps_offset=1, clip_sample=False)
    pipe = StableDiffusionPipeline(vae=vae, unet=unet, scheduler=scheduler,
                                  text_encoder=None, tokenizer=None, safety_checker=None,
                                  feature_extractor=None, requires_safety_checker=False)
    student = StudentSampler.__new__(StudentSampler)
    student.cfg = SimpleNamespace(student_resolution=16, student_guidance=2.0,
                                  student_steps=4, activation_checkpointing=True)
    student.dtype, student.device = torch.float32, torch.device("cpu")
    student.pipe, student.scheduler, student.has_adapter = pipe, scheduler, True
    scheduler.set_timesteps(4)
    return student


class Trace:
    def __init__(self):
        self.values, self.gradients = {}, {}

    def record(self, name, tensor):
        if name in self.values:
            raise AssertionError(f"Duplicate trace record: {name}")
        self.values[name] = tensor.detach().clone()
        if tensor.requires_grad:
            tensor.register_hook(lambda grad: self.gradients.__setitem__(name, grad.detach().clone()))


class SamplerConsistencyTests(unittest.TestCase):
    def setUp(self):
        self.rng = torch.random.fork_rng(devices=[])
        self.rng.__enter__()
        torch.manual_seed(329)
        self.student = tiny_student()
        self.conditioning = torch.randn(2, 3, 8)
        self.noise = self.student.noise(2026)

    def tearDown(self):
        self.rng.__exit__(None, None, None)

    def test_noise_is_always_generated_in_cpu_float32_then_cast(self):
        self.student.dtype = torch.float16
        actual = self.student.noise(123)
        expected = torch.randn(actual.shape, generator=torch.Generator().manual_seed(123),
                               dtype=torch.float32).half()
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        old_pipeline_noise = torch.randn(actual.shape, generator=torch.Generator().manual_seed(123),
                                         dtype=torch.float16)
        self.assertFalse(torch.equal(actual, old_pipeline_noise))

    def test_shared_sampler_preserves_original_trajectory(self):
        # Literal pre-change sampler forward path, including float32 VAE decode.
        student = self.student
        with torch.no_grad():
            latents = self.noise.clone() * student.scheduler.init_noise_sigma
            for t in student.scheduler.timesteps:
                x = student.scheduler.scale_model_input(torch.cat([latents, latents]), t)
                unconditional, conditional = student.pipe.unet(
                    x, t, encoder_hidden_states=self.conditioning, return_dict=False)[0].chunk(2)
                eps = unconditional + student.cfg.student_guidance * (conditional - unconditional)
                latents = student.scheduler.step(eps, t, latents, eta=0.0, return_dict=False)[0]
            decoded = student.pipe.vae.decode(latents.float() / student.pipe.vae.config.scaling_factor,
                                             return_dict=False)[0]
            expected = (decoded / 2 + 0.5).clamp(0, 1)
        actual = student.sample(self.noise, self.conditioning)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        with patch.object(student, "conditioning", return_value=self.conditioning):
            original, adapted = paired_images(student, "same prompt", 2026)
        torch.testing.assert_close(adapted, actual, rtol=0, atol=0)
        with student.original():
            reference = student.sample(self.noise, self.conditioning)
        torch.testing.assert_close(original, reference, rtol=0, atol=0)
        self.assertGreater(float((adapted - original).abs().max()), 1e-6)

    def test_checkpointing_and_trace_preserve_outputs_and_parameter_gradients(self):
        outputs, gradients = [], []
        for checkpointing, traced in ((False, False), (True, False), (False, True), (True, True)):
            self.student.pipe.unet.zero_grad(set_to_none=True)
            trace = Trace() if traced else None
            image = self.student.sample(self.noise, self.conditioning, 2,
                                        checkpointing=checkpointing, trace=trace)
            image.square().mean().backward()
            outputs.append(image.detach())
            gradients.append(torch.cat([p.grad.flatten() for p in self.student.parameters()]))
            if trace is not None:
                self.assertEqual(len(trace.values), 4 * 3 + 3)
                self.assertNotIn("denoise/00/output", trace.gradients)
                for name in ("denoise/02/input", "denoise/02/prediction", "denoise/03/output",
                             "vae/input", "vae/output", "image/output"):
                    self.assertIn(name, trace.gradients)
                    self.assertTrue(torch.isfinite(trace.gradients[name]).all())
        for output, gradient in zip(outputs[1:], gradients[1:]):
            torch.testing.assert_close(output, outputs[0], rtol=0, atol=0)
            torch.testing.assert_close(gradient, gradients[0], rtol=1e-5, atol=1e-7)

    def test_fixed_prefix_replay_and_finite_difference_match_truncated_derivative(self):
        student = self.student
        prefix = student.freeze_prefix(self.noise, self.conditioning, 2)
        self.assertFalse(prefix.requires_grad)
        live = student.sample(self.noise, self.conditioning, 2, checkpointing=False)
        fixed = student.sample(self.noise, self.conditioning, 2, checkpointing=False, prefix=prefix)
        torch.testing.assert_close(fixed, live, rtol=0, atol=0)
        parameters = student.parameters()
        grads = torch.autograd.grad(fixed.square().mean(), parameters)
        magnitude = torch.cat([g.flatten() for g in grads]).norm()
        self.assertGreater(float(magnitude), 0)
        direction = [g / magnitude for g in grads]
        originals = [p.detach().clone() for p in parameters]
        epsilon = 0.005
        losses = []
        for sign in (-1, 1):
            with torch.no_grad():
                for parameter, original, d in zip(parameters, originals, direction):
                    parameter.copy_(original + sign * epsilon * d)
            image = student.sample(self.noise, self.conditioning, 2, checkpointing=False, prefix=prefix)
            losses.append(float(image.square().mean().detach()))
        with torch.no_grad():
            for parameter, original in zip(parameters, originals):
                parameter.copy_(original)
        numerical = (losses[1] - losses[0]) / (2 * epsilon)
        self.assertAlmostEqual(numerical, float(magnitude), delta=max(1e-5, float(magnitude) * 0.04))
        with self.assertRaisesRegex(ValueError, "requires gradient_steps"):
            student.sample(self.noise, self.conditioning, prefix=prefix)

    def test_gated_twenty_step_forward_replay_and_export(self):
        student = self.student
        student.scheduler = DDIMScheduler(num_train_timesteps=1000, steps_offset=1, clip_sample=False)
        student.scheduler.set_timesteps(20)
        student.cfg.student_steps, student.cfg.lora_active_steps = 20, 4
        args = (self.noise, self.conditioning)
        adapter_states = []
        predict = student._predict

        def observe(*inputs):
            layer = student.pipe.unet.down_blocks[1].attentions[0].transformer_blocks[0].attn1.to_q
            adapter_states.append(not layer.disable_adapters)
            return predict(*inputs)

        with patch.object(student, '_predict', side_effect=observe):
            direct = student.sample(*args)
        self.assertEqual(adapter_states, [False] * 16 + [True] * 4)
        with student.original():
            prefix = student.freeze_prefix(*args, 4)
            reference = student.sample(*args)
            torch.testing.assert_close(student.sample(*args, prefix=prefix), reference, rtol=0, atol=0)
        self.assertFalse(torch.equal(reference, direct))
        replay = student.sample(*args, 4, prefix=prefix)
        torch.testing.assert_close(replay, direct, rtol=0, atol=0)
        params = student.parameters()
        gradients = torch.autograd.grad(replay.square().mean(), params)
        live = student.sample(*args, 4, checkpointing=False)
        for cached, actual in zip(gradients, torch.autograd.grad(live.square().mean(), params)):
            torch.testing.assert_close(cached, actual)
        self.assertTrue(any(g.abs().max() > 0 for g in gradients))
        with tempfile.TemporaryDirectory() as directory:
            state = get_peft_model_state_dict(student.pipe.unet)
            StableDiffusionPipeline.save_lora_weights(directory,
                unet_lora_layers=convert_state_dict_to_diffusers(state), safe_serialization=True)
            self.assertEqual(checkpoint_roundtrip(student, Path(directory), *args)['max_abs'], 0.)

    def test_exported_lora_roundtrip_compares_actual_generated_tensor(self):
        with tempfile.TemporaryDirectory() as tmp:
            checkpoint = Path(tmp)
            state = get_peft_model_state_dict(self.student.pipe.unet)
            StableDiffusionPipeline.save_lora_weights(
                save_directory=str(checkpoint),
                unet_lora_layers=convert_state_dict_to_diffusers(state), safe_serialization=True)
            with patch("requests.sessions.Session.request",
                       side_effect=AssertionError("Roundtrip attempted network access")):
                report = checkpoint_roundtrip(self.student, checkpoint, self.noise, self.conditioning)
            self.assertEqual(report["status"], "within_tolerance")
            self.assertEqual(report["tensor_shape"], [1, 3, 16, 16])
            self.assertEqual(report["max_abs"], 0.0)

    def test_pickscore_trace_and_checkpoint_override_share_same_backward(self):
        features = PickScoreFeatures.__new__(PickScoreFeatures)
        features.use_checkpoint = True
        features.resize, features.crop = 16, (12, 12)
        features.mean, features.std = torch.zeros(1, 3, 1, 1), torch.ones(1, 3, 1, 1)
        features.model = SimpleNamespace(vision_model=lambda pixel_values: SimpleNamespace(
            pooler_output=pixel_values.square().mean((-1, -2))))
        gradients = []
        for checkpointing in (False, True):
            image = torch.rand(1, 3, 16, 16, generator=torch.Generator().manual_seed(123)).requires_grad_()
            trace = Trace()
            encoded = features.encode_images(image, checkpointing=checkpointing, trace=trace)
            encoded.sum().backward()
            gradients.append(image.grad)
            self.assertEqual(set(trace.gradients), {"pickscore/images", "pickscore/pixels", "pickscore/features"})
        torch.testing.assert_close(gradients[0], gradients[1], rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
