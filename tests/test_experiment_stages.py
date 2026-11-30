import argparse
import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

from distillation import experiment


class ExperimentStagesTests(unittest.TestCase):
    def test_cpu_preparation_geometry_stop_and_failed_evaluation_resume(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            config = root / 'config.json'
            config.write_text(json.dumps({'student_variant': 'fp16', 'updates': 2}))
            args = argparse.Namespace(
                config=config, output=root / 'run', train_pairs=64, eval_pairs=8,
                eval_samples=2, updates=2, precision='fp16', manifest=None,
                images=None, max_rows=100000, allow_unlabeled=False,
                prepare_only=True, stop_after=None, resume=False,
            )

            def cached_data(output, *unused, **kwargs):
                path = output / 'data' / 'comparisons.jsonl'
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(json.dumps({'prompt': 'A test prompt', 'split': 'train', 'images': ['a', 'b']}) + '\n')
                return path

            api = Mock()
            api.model_info.return_value.sha = 'a' * 40
            with contextlib.redirect_stdout(io.StringIO()), \
                    patch.object(experiment, 'data', side_effect=cached_data), \
                    patch.object(experiment, 'prepare_model_cache', return_value=[]), \
                    patch('huggingface_hub.HfApi', return_value=api), \
                    patch.object(experiment.torch.cuda, 'is_available', return_value=False), \
                    patch.object(experiment.subprocess, 'Popen') as spawn:
                experiment.run(args)
            spawn.assert_not_called()
            self.assertEqual(api.model_info.call_count, 3)
            self.assertEqual(json.loads((args.output / 'status.json').read_text())['status'], 'prepared')
            request = (args.output / 'request.json').read_text()

            launched = []
            evaluation_attempts = 0

            def stage_process(command, **kwargs):
                nonlocal evaluation_attempts
                stage = command[command.index('--stage') + 1]
                launched.append(stage)
                if stage == 'evaluate':
                    evaluation_attempts += 1
                code = int(stage == 'evaluate' and evaluation_attempts == 1)
                return Mock(stdout=io.StringIO('stage output\n'), wait=Mock(return_value=code))

            args.prepare_only = False
            args.stop_after = 'geometry'
            args.resume = True
            with contextlib.redirect_stdout(io.StringIO()), \
                    patch.object(experiment, 'data', side_effect=cached_data), \
                    patch('huggingface_hub.HfApi', side_effect=AssertionError('Unexpected online API call')), \
                    patch.object(experiment, 'prepare_model_cache', side_effect=AssertionError('Unexpected download')), \
                    patch.object(experiment.torch.cuda, 'is_available', return_value=True), \
                    patch.object(experiment.torch.cuda, 'get_device_name', return_value='test GPU'), \
                    patch.object(experiment.torch.cuda, 'get_device_properties',
                                 return_value=argparse.Namespace(total_memory=24 * 2**30)), \
                    patch.object(experiment.platform, 'platform', return_value='test platform'), \
                    patch.object(experiment.importlib.metadata, 'version', return_value='test'), \
                    patch.object(experiment.subprocess, 'Popen', side_effect=stage_process):
                experiment.run(args)
                self.assertEqual(launched, ['geometry'])
                self.assertEqual(json.loads((args.output / 'status.json').read_text())['status'], 'ready_for_training')
                # A repeated geometry-only request must not fall through to training.
                experiment.run(args)
                self.assertEqual(launched, ['geometry'])
                args.stop_after = None
                with self.assertRaisesRegex(RuntimeError, 'evaluate failed'):
                    experiment.run(args)
                self.assertEqual(launched, ['geometry', 'train', 'evaluate'])
                self.assertEqual(json.loads((args.output / 'status.json').read_text())['status'], 'failed')
                self.assertTrue((args.output / 'geometry.complete').exists())
                self.assertTrue((args.output / 'train.complete').exists())
                self.assertFalse((args.output / 'evaluate.complete').exists())
                # Retry evaluation without repeating completed training or geometry.
                experiment.run(args)
            self.assertEqual(launched, ['geometry', 'train', 'evaluate', 'evaluate', 'report'])
            self.assertEqual(json.loads((args.output / 'status.json').read_text())['status'], 'complete')
            self.assertEqual((args.output / 'request.json').read_text(), request)
            # A real experiment-setting change must still be rejected on resume.
            args.updates = 100
            with patch.object(experiment.torch.cuda, 'is_available', return_value=True):
                with self.assertRaisesRegex(ValueError, 'Run settings changed'):
                    experiment.run(args)

    def test_student_prefetch_keeps_variant_and_required_default_components(self):
        files = ['model_index.json', 'tokenizer/vocab.json', 'tokenizer/merges.txt',
                 'scheduler/scheduler_config.json', 'feature_extractor/preprocessor_config.json',
                 'v1-5-pruned.safetensors']
        for component, basename in [('unet', 'diffusion_pytorch_model'),
                                    ('vae', 'diffusion_pytorch_model'),
                                    ('text_encoder', 'model'), ('safety_checker', 'model')]:
            files.extend([f'{component}/config.json', f'{component}/{basename}.safetensors'])
            if component != 'safety_checker':
                files.append(f'{component}/{basename}.fp16.safetensors')
        selected = experiment.student_cache_files(files, 'fp16')
        self.assertIn('unet/diffusion_pytorch_model.fp16.safetensors', selected)
        self.assertIn('safety_checker/model.safetensors', selected)
        self.assertIn('tokenizer/merges.txt', selected)
        self.assertNotIn('v1-5-pruned.safetensors', selected)
        self.assertNotIn('unet/diffusion_pytorch_model.safetensors', selected)
        with self.assertRaisesRegex(ValueError, 'safetensors variant'):
            experiment.student_cache_files([p for p in files if '.fp16.' not in p], 'fp16')


if __name__ == '__main__':
    unittest.main()
