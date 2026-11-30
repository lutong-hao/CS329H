"""Exercise the production sampler with real tiny Diffusers/CLIP/PEFT models on CPU.

Random tiny weights establish wiring/numerics, not pretrained quality or CUDA AMP.
No model files are downloaded.
"""
import copy
from dataclasses import replace
from pathlib import Path
import tempfile
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
from diffusers import AutoencoderKL, DDIMScheduler, StableDiffusionPipeline, UNet2DConditionModel
from diffusers.utils import convert_state_dict_to_diffusers
from peft import LoraConfig, get_peft_model_state_dict
from transformers import CLIPConfig, CLIPModel, CLIPTextConfig, CLIPVisionConfig

from distillation.config import Config
from distillation.models import StudentSampler, PickScoreFeatures, load_adapter
from distillation.probe import fixed_batch_numerics, compare_features
from distillation.controlled_diagnostic import replay_backward, fixed_plan
from distillation.comparisons import geometry_matrices
from distillation.transport import Transport, preservation
from distillation.diagnostics import diversity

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


def test_real_sampler_fixed_prefix_gradient_checkpoint_and_stage_trace():
    student, features, conditioning = tiny_models()
    before = [p.detach().clone() for p in student.parameters()]
    report = fixed_batch_numerics(student, features, 13, conditioning, torch.linspace(-.2, .3, 16)[None],
                                  step_sizes=(.003, .001))
    assert report['checkpoint_gradient_difference']['status'] == 'within_tolerance'
    assert min(row['relative_error'] for row in report['finite_difference']) < .03
    stages = report['checkpoint_on']['stages']
    assert all(name in stages for name in ['suffix_input', 'vae_image', 'pickscore_pixels', 'pickscore_features'])
    assert len([k for k in stages if k.endswith('_latent')]) == 8
    assert all(torch.equal(p, old) for p, old in zip(student.parameters(), before))
    assert all(p.grad is None for p in student.parameters())
    assert not student.cfg.activation_checkpointing


def test_four_sample_actual_sinkhorn_replay_matches_direct_backward_and_updates():
    student, features, conditioning = tiny_models()
    student.cfg.gradient_steps = student.cfg.student_steps  # CPU direct/replay chain-rule test.
    seeds = [11, 12, 13, 14]
    def sample(seed):
        return features.encode_images(student.sample(student.noise(seed), conditioning, student.cfg.gradient_steps))
    with torch.no_grad():
        current = torch.cat([sample(seed) for seed in seeds])
    torch.manual_seed(1234)
    target = current + torch.randn_like(current) * .1
    u = torch.linalg.qr(torch.randn(16, 4)).Q
    geometry = {'U': u, 'root': torch.eye(4)[None]}
    transport = Transport(.05)
    def loss(x):
        return transport(x[None], target[None], geometry, torch.tensor([0])) + .001 * preservation(x, current, u)
    direct = torch.autograd.grad(loss(torch.cat([sample(seed) for seed in seeds])), student.parameters())
    scaler = torch.amp.GradScaler('cpu', enabled=False)
    replay_backward(current, seeds, sample, loss, scaler, lambda a, b, _: compare_features(a, b))
    for p, expected in zip(student.parameters(), direct):
        torch.testing.assert_close(p.grad, expected, atol=2e-6, rtol=1e-3)
    before = float(loss(current))
    optimizer = torch.optim.SGD(student.parameters(), lr=.01)
    optimizer.step()
    with torch.no_grad():
        after = float(loss(torch.cat([sample(seed) for seed in seeds])))
    assert after < before, (before, after)


def test_export_reload_compares_actual_generated_tensors():
    student, features, conditioning = tiny_models()
    expected = student.sample(student.noise(31), conditioning)
    with student.original():
        original = student.sample(student.noise(31), conditioning)
    assert not torch.equal(expected, original)
    with tempfile.TemporaryDirectory() as tmp:
        state = {k: v.detach().clone() for k, v in get_peft_model_state_dict(student.pipe.unet).items()}
        StableDiffusionPipeline.save_lora_weights(save_directory=tmp,
            unet_lora_layers=convert_state_dict_to_diffusers(state), safe_serialization=True)
        student.pipe.unet.delete_adapters('default')
        student.has_adapter = False
        with patch('requests.sessions.Session.request', side_effect=AssertionError('Unexpected download')):
            load_adapter(student, Path(tmp))
        actual = student.sample(student.noise(31), conditioning)
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    torch.testing.assert_close(student.noise(31), student.noise(31), atol=0, rtol=0)


def test_balanced_geometry_includes_student_directions_without_changing_targets():
    rng = np.random.default_rng(329)
    teacher = rng.normal(size=(8, 4, 6)); teacher[..., 3:] = 0
    original = rng.normal(size=(8, 4, 6)); original[..., :3] = 0
    anchors = np.concatenate([teacher, original], axis=1)
    mask = np.array([True] * 6 + [False] * 2)
    h, _, _, u, hc, roots = geometry_matrices(anchors, mask, rank=6)
    expected = (np.einsum('nld,nle->de', teacher[mask], teacher[mask]) +
                np.einsum('nld,nle->de', original[mask], original[mask])) / 48
    np.testing.assert_allclose(h, expected, atol=1e-12)
    np.testing.assert_allclose(roots @ roots.transpose(0, 2, 1), hc, atol=1e-12)
    altered = anchors.copy(); altered[~mask] *= 100
    np.testing.assert_array_equal(geometry_matrices(altered, mask, 6)[0], h)
    assert teacher.shape[1] == 4
    assert diversity(torch.ones(4, 6)) == 0
    assert diversity(torch.from_numpy(teacher[0])) > 0


def test_sample_controls_keep_first_two_noises_identical():
    two, four = fixed_plan(20, 4, 329, 2, 4), fixed_plan(20, 4, 329, 4, 4)
    for a, b in zip(two, four):
        assert a['prompt_id'] == b['prompt_id']
        assert a['student_seeds'] == b['student_seeds'][:2]
        assert a['teacher_indices'] == b['teacher_indices'] == [0, 1, 2, 3]


def test_half_precision_base_restores_exact_fp32_adapter_values():
    student, _, _ = tiny_models()
    expected = {k: v.detach().clone() for k, v in get_peft_model_state_dict(student.pipe.unet).items()}
    with tempfile.TemporaryDirectory() as tmp:
        StableDiffusionPipeline.save_lora_weights(save_directory=tmp,
            unet_lora_layers=convert_state_dict_to_diffusers(expected), safe_serialization=True)
        student.pipe.unet.delete_adapters('default')
        student.pipe.unet.half()
        load_adapter(student, tmp)
    name = next(iter(student.pipe.unet.peft_config))
    actual = get_peft_model_state_dict(student.pipe.unet, adapter_name=name)
    assert all(v.dtype == torch.float32 and torch.equal(v, expected[k]) for k, v in actual.items())


def test_diagnostic_export_saves_updated_weights_and_leaves_model_unchanged(tmp_path):
    from distillation.controlled_diagnostic import export_adapter
    student, _, _ = tiny_models()
    initial = {k: v.detach().clone() for k, v in get_peft_model_state_dict(student.pipe.unet).items()}
    with torch.no_grad():
        for p in student.parameters():
            p.add_(.0137)
    trained = {k: v.detach().clone() for k, v in get_peft_model_state_dict(student.pipe.unet).items()}
    assert all(not torch.equal(trained[k], initial[k]) for k in trained)
    (tmp_path / 'comparison-features.pt').write_bytes(b'fixture bank')
    export_adapter(student, student.cfg, tmp_path,
                   {'geometry.pt': 'g', 'data/comparisons.jsonl': 'm'}, tmp_path)
    assert all(torch.equal(v, trained[k]) for k, v in get_peft_model_state_dict(student.pipe.unet).items())
    student.pipe.unet.delete_adapters('default')
    student.has_adapter = False
    load_adapter(student, tmp_path / 'adapter-final')
    name = next(iter(student.pipe.unet.peft_config))
    actual = get_peft_model_state_dict(student.pipe.unet, adapter_name=name)
    assert all(torch.equal(v, trained[k]) for k, v in actual.items())
