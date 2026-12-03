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
    def test_variable_preparation_preserves_capacity_and_passes_selection_contract(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            config = root / 'config.json'
            config.write_text(json.dumps(dict(teacher_source='cached_comparisons',
                variable_teacher_samples=True, min_teacher_samples=16, teacher_samples=32,
                teacher_batch=32, geometry_anchors='balanced_fill', ot_sample_policy='match_teacher')))
            args = argparse.Namespace(config=config, output=root / 'run', train_pairs=64,
                eval_pairs=8, eval_samples=4, updates=None, precision='fp32', manifest=root / 'manifest.jsonl',
                images=root, max_rows=100000, allow_unlabeled=True, prepare_only=True,
                stop_after=None, resume=False)
            def cached_data(output, *unused, **kwargs):
                self.assertEqual(kwargs['teacher_samples'], 32)
                self.assertEqual(kwargs['min_teacher_samples'], 16)
                self.assertTrue(kwargs['variable_teacher_samples'])
                path = output / 'data/comparisons.jsonl'
                path.parent.mkdir()
                records = [dict(prompt=f'prompt {i}', split='train',
                                images=[f'{i}-{j}.jpg' for j in range(m)]) for i, m in enumerate((16, 24))]
                path.write_text(''.join(json.dumps(row)+'\n' for row in records))
                return path
            api = Mock()
            api.model_info.return_value.sha = 'a' * 40
            with contextlib.redirect_stdout(io.StringIO()), \
                    patch.object(experiment, 'data', side_effect=cached_data), \
                    patch.object(experiment, 'prepare_model_cache', return_value=[]), \
                    patch('huggingface_hub.HfApi', return_value=api), \
                    patch.object(experiment.torch.cuda, 'is_available', return_value=False):
                experiment.run(args)
            saved = json.loads((args.output / 'resolved-config.json').read_text())
            self.assertEqual(saved['teacher_samples'], 32)
            self.assertEqual(saved['ot_sample_policy'], 'match_teacher')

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
                path.write_text(json.dumps({'prompt': 'A test prompt', 'split': 'train',
                                            'images': ['a.jpg', 'b.jpg']}) + '\n')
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
            # Old native-image requests predate teacher_image_policy. Resuming
            # them must preserve their identity, while a crop policy change
            # still requires a fresh experiment.
            request_path = args.output / 'request.json'
            legacy_request = json.loads(request_path.read_text())
            legacy_request['config'].pop('teacher_image_policy', None)
            request_path.write_text(json.dumps(legacy_request))
            request = request_path.read_text()

            launched = []
            evaluation_attempts = 0

            def stage_process(command, **kwargs):
                nonlocal evaluation_attempts
                stage = command[command.index('--stage') + 1]
                launched.append(stage)
                self.assertEqual(command[command.index('--config') + 1],
                                 str(args.output.resolve() / 'resolved-config.json'))
                if getattr(args, 'stop_after_updates', None) is not None and stage == 'train':
                    self.assertEqual(command[command.index('--stop-after-updates') + 1], '1')
                else:
                    self.assertNotIn('--stop-after-updates', command)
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
                # A benchmark is an execution boundary, not a new experiment.
                resolved = (args.output / 'resolved-config.json').read_bytes()
                args.stop_after_updates = 1
                experiment.run(args)
                self.assertEqual(launched, ['geometry', 'train'])
                self.assertFalse((args.output / 'train.complete').exists())
                self.assertFalse((args.output / 'evaluate.complete').exists())
                status = json.loads((args.output / 'status.json').read_text())
                self.assertEqual(status['status'], 'benchmark_complete')
                self.assertEqual(status['configured_updates'], 2)
                self.assertEqual((args.output / 'resolved-config.json').read_bytes(), resolved)
                self.assertEqual((args.output / 'request.json').read_text(), request)
                args.stop_after_updates = None
                with self.assertRaisesRegex(RuntimeError, 'evaluate failed'):
                    experiment.run(args)
                self.assertEqual(launched, ['geometry', 'train', 'train', 'evaluate'])
                self.assertEqual(json.loads((args.output / 'status.json').read_text())['status'], 'failed')
                self.assertTrue((args.output / 'geometry.complete').exists())
                self.assertTrue((args.output / 'train.complete').exists())
                self.assertFalse((args.output / 'evaluate.complete').exists())
                # Retry evaluation without repeating completed training or geometry.
                experiment.run(args)
            self.assertEqual(launched, ['geometry', 'train', 'train', 'evaluate', 'evaluate', 'report'])
            self.assertEqual(json.loads((args.output / 'status.json').read_text())['status'], 'complete')
            self.assertEqual((args.output / 'request.json').read_text(), request)
            config.write_text(json.dumps({'student_variant': 'fp16', 'updates': 2,
                                          'teacher_image_policy': 'student_resolution'}))
            with patch.object(experiment.torch.cuda, 'is_available', return_value=True):
                with self.assertRaisesRegex(ValueError, 'Run settings changed'):
                    experiment.run(args)
            config.write_text(json.dumps({'student_variant': 'fp16', 'updates': 2}))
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
