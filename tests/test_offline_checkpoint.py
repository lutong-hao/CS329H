"""Exercise the actual Diffusers adapter loader without model downloads or CUDA."""
import copy
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
from diffusers import StableDiffusionPipeline, UNet2DConditionModel
from diffusers.utils import convert_state_dict_to_diffusers
from peft import LoraConfig, get_peft_model_state_dict

from distillation import experiment, models
from distillation.config import Config


class ReloadComplete(Exception):
    """Stop evaluation before it would construct the full PickScore model."""


def tiny_unet():
    return UNet2DConditionModel(
        sample_size=8, in_channels=4, out_channels=4, layers_per_block=1,
        block_out_channels=(16, 32), norm_num_groups=8,
        down_block_types=('DownBlock2D', 'CrossAttnDownBlock2D'),
        up_block_types=('CrossAttnUpBlock2D', 'UpBlock2D'),
        cross_attention_dim=8, attention_head_dim=4,
    )


class OfflineCheckpointTests(unittest.TestCase):
    def test_evaluation_restores_local_safetensors_adapter_while_offline(self):
        with torch.random.fork_rng(devices=[]), tempfile.TemporaryDirectory() as tmp:
            torch.manual_seed(329)
            source = tiny_unet().eval()
            base_weights = copy.deepcopy(source.state_dict())
            source.add_adapter(LoraConfig(
                r=2, lora_alpha=2, init_lora_weights=False,
                target_modules=['to_q', 'to_k', 'to_v', 'to_out.0'],
            ))
            expected_adapter = {
                name: value.detach().clone()
                for name, value in get_peft_model_state_dict(source).items()
            }
            root = Path(tmp)
            checkpoint = root / 'checkpoint-000002'
            # This is the same serialization API and conversion used by train.py.
            StableDiffusionPipeline.save_lora_weights(
                save_directory=str(checkpoint),
                unet_lora_layers=convert_state_dict_to_diffusers(expected_adapter),
                safe_serialization=True,
            )
            self.assertTrue((checkpoint / 'pytorch_lora_weights.safetensors').is_file())
            (root / 'data').mkdir()
            (root / 'data' / 'comparisons.jsonl').write_text('')
            (root / 'latest-checkpoint.txt').write_text(str(checkpoint) + '\n')
            torch.save({}, root / 'comparison-features.pt')
            torch.save({}, root / 'geometry.pt')

            restored = tiny_unet().eval()
            restored.load_state_dict(base_weights)
            pipe = StableDiffusionPipeline(
                vae=None, text_encoder=None, tokenizer=None, unet=restored,
                scheduler=None, safety_checker=None, feature_extractor=None,
                requires_safety_checker=False,
            )
            student = SimpleNamespace(pipe=pipe, has_adapter=False)
            cfg = Config(output=str(root))
            with patch('diffusers.loaders.lora_base.HF_HUB_OFFLINE', True), \
                    patch('requests.sessions.Session.request',
                          side_effect=AssertionError('Checkpoint reload attempted a network request')), \
                    patch.object(models, 'StudentSampler', return_value=student), \
                    patch('distillation.matched_evaluation.validate_inputs',
                          return_value=(cfg, 2, {'source_sha256': {}})), \
                    patch.object(models, 'PickScoreFeatures', side_effect=ReloadComplete):
                # The evaluation entry point must get past the real adapter loader.
                # No full reward model or CUDA tensor is constructed afterward.
                with self.assertRaises(ReloadComplete):
                    experiment.evaluate(cfg)
            self.assertTrue(student.has_adapter)
            self.assertEqual(len(restored.peft_config), 1)
            adapter_name = next(iter(restored.peft_config))
            actual_adapter = get_peft_model_state_dict(restored, adapter_name=adapter_name)
            self.assertEqual(set(actual_adapter), set(expected_adapter))
            for name, expected in expected_adapter.items():
                torch.testing.assert_close(actual_adapter[name], expected, rtol=0, atol=0)

            # Confirm loading affects actual inference, rather than only accepting
            # filenames or registering empty adapter metadata.
            latents = torch.randn(1, 4, 8, 8)
            conditioning = torch.randn(1, 4, 8)
            with torch.no_grad():
                expected = source(latents, 1, conditioning).sample
                actual = restored(latents, 1, conditioning).sample
                restored.disable_adapters()
                original = restored(latents, 1, conditioning).sample
            torch.testing.assert_close(actual, expected)
            self.assertGreater(float((actual - original).abs().max()), 1e-5)


if __name__ == '__main__':
    unittest.main()
