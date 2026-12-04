"""Check the published sampler with randomly initialized tiny CPU models."""
from pathlib import Path
from unittest.mock import patch

import torch
from diffusers import AutoencoderKL, DDIMScheduler, StableDiffusionPipeline, UNet2DConditionModel
from diffusers.utils import convert_state_dict_to_diffusers
from peft import LoraConfig, get_peft_model_state_dict
from transformers import CLIPConfig, CLIPModel, CLIPTextConfig, CLIPVisionConfig

from experiments.spot512.runtime.config import Config
from experiments.spot512.runtime.models import StudentSampler, PickScoreFeatures
from experiments.spot512.gated_sampling import sample_gated
from experiments.spot512.tensor_utils import validate_cache_config

torch.set_num_threads(1)

def tiny_models():
    torch.manual_seed(123)
    cfg = Config(precision='fp32', student_resolution=16, student_steps=10, gradient_steps=8,
                 activation_checkpointing=False, lora_rank=2)
    unet = UNet2DConditionModel(sample_size=8, in_channels=4, out_channels=4, layers_per_block=1,
        block_out_channels=(8, 16), norm_num_groups=4,
        down_block_types=('DownBlock2D', 'CrossAttnDownBlock2D'),
        up_block_types=('CrossAttnUpBlock2D', 'UpBlock2D'), cross_attention_dim=8, attention_head_dim=4)
    unet.eval().requires_grad_(False)
    unet.add_adapter(LoraConfig(r=2, lora_alpha=2, init_lora_weights=False,
        target_modules=['to_q', 'to_k', 'to_v', 'to_out.0']))
    vae = AutoencoderKL(in_channels=3, out_channels=3, latent_channels=4, block_out_channels=(8, 16),
        down_block_types=('DownEncoderBlock2D', 'DownEncoderBlock2D'),
        up_block_types=('UpDecoderBlock2D', 'UpDecoderBlock2D'), norm_num_groups=4).eval().requires_grad_(False)
    scheduler = DDIMScheduler(num_train_timesteps=100, clip_sample=False)
    scheduler.set_timesteps(cfg.student_steps)
    pipe = StableDiffusionPipeline(vae=vae, unet=unet, scheduler=scheduler, text_encoder=None,
        tokenizer=None, safety_checker=None, feature_extractor=None, requires_safety_checker=False)
    student = StudentSampler.__new__(StudentSampler)
    student.cfg, student.dtype, student.device = cfg, torch.float32, torch.device('cpu')
    student.pipe, student.scheduler, student.has_adapter = pipe, scheduler, True
    features = PickScoreFeatures.__new__(PickScoreFeatures)
    features.model = CLIPModel(CLIPConfig.from_text_vision_configs(
        CLIPTextConfig(vocab_size=16, hidden_size=16, intermediate_size=32, num_hidden_layers=1, num_attention_heads=2),
        CLIPVisionConfig(hidden_size=16, intermediate_size=32, num_hidden_layers=1, num_attention_heads=2,
                         image_size=16, patch_size=4), projection_dim=8)).eval().requires_grad_(False)
    features.use_checkpoint = False
    features.resize, features.crop = 16, (16, 16)
    features.mean, features.std = torch.zeros(1, 3, 1, 1), torch.ones(1, 3, 1, 1)
    return student, features, torch.randn(2, 4, 8)


def test_real_gated_sampler_derivative_and_checkpoint_replay():
    student, features, conditioning = tiny_models()
    params = student.parameters()
    noise = student.noise(91)
    cotangent = torch.linspace(-.2, .3, 16)[None]

    def objective(checkpointing=False):
        image = sample_gated(student, noise, conditioning, 2, checkpointing=checkpointing)
        return (features.encode_images(image, checkpointing=checkpointing) * cotangent).sum()

    direct = torch.autograd.grad(objective(), params)
    replayed = torch.autograd.grad(objective(True), params)
    for actual, expected in zip(replayed, direct):
        torch.testing.assert_close(actual, expected, atol=2e-6, rtol=1e-3)
    norm = torch.cat([g.flatten() for g in direct]).norm()
    directions = [g / norm for g in direct]
    originals = [p.detach().clone() for p in params]
    errors = []
    try:
        for radius in [1e-3, 3e-4]:
            values = []
            for sign in [1, -1]:
                with torch.no_grad():
                    for p, original, d in zip(params, originals, directions):
                        p.copy_(original + sign * radius * d)
                    values.append(float(objective()))
            observed = (values[0] - values[1]) / (2 * radius)
            errors.append(abs(observed - float(norm)) / float(norm))
    finally:
        with torch.no_grad():
            for p, original in zip(params, originals):
                p.copy_(original)
    assert min(errors) < .03, errors


def test_real_gated_export_reload_is_identical_and_stays_frozen(tmp_path):
    student, _, conditioning = tiny_models()
    noise = student.noise(31)
    with torch.no_grad():
        expected = sample_gated(student, noise, conditioning, 2)
    state = get_peft_model_state_dict(student.pipe.unet)
    StableDiffusionPipeline.save_lora_weights(
        save_directory=tmp_path,
        unet_lora_layers=convert_state_dict_to_diffusers(state),
        safe_serialization=True,
    )
    student.pipe.unet.delete_adapters('default')
    student.has_adapter = False
    with patch('requests.sessions.Session.request', side_effect=AssertionError('Unexpected model download')):
        student.load_adapter(Path(tmp_path))
    student.pipe.unet.requires_grad_(False)
    with torch.no_grad():
        actual = sample_gated(student, noise, conditioning, 2)
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    assert not any(p.requires_grad for p in student.pipe.unet.parameters())


def test_rejects_a_different_sampler_cache():
    import pytest
    cfg = Config(precision='fp32', student_resolution=512, student_steps=10)
    validate_cache_config(cfg)
    cfg.student_steps = 20
    with pytest.raises(ValueError, match='10-step'):
        validate_cache_config(cfg)
