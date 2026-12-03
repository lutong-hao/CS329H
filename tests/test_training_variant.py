import contextlib
import errno
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

import torch

from cluster import fork_training as variant
from distillation import experiment
from distillation.config import Config, fingerprint, protocol, write_json


class TrainingVariantTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name).resolve()
        self.source = self.root / 'source'
        self.output = self.root / 'lower-lr'
        self.source.mkdir()
        data = self.source / 'data'
        (data / 'images').mkdir(parents=True)
        comparisons = []
        for i in range(72):
            names, checksums = [], []
            for j in range(2):
                name = f'images/{i}-{j}.jpg'
                (data / name).write_bytes(f'unmodified teacher image {i} {j}'.encode())
                names.append(name)
                checksums.append(variant.digest(data / name))
            comparisons.append(dict(prompt=f'Prompt {i}', prompt_id=i, images=names,
                                    image_sha256=checksums, winner=None,
                                    split='train' if i < 64 else 'heldout'))
        content = ''.join(json.dumps(row) + '\n' for row in comparisons)
        (data / 'comparisons.jsonl').write_text(content)
        self.manifest = self.root / 'original-input.jsonl'
        self.manifest.write_text('Original source manifest bytes\n')
        checksum = variant.digest(data / 'comparisons.jsonl')
        cfg = Config(output=str(self.source), prompts=str(self.source / 'train-prompts.jsonl'),
                     teacher_source='cached_comparisons', teacher_revision=checksum,
                     comparison_manifest_sha256=checksum, teacher_samples=2,
                     teacher_batch=2, anchors_per_source=2, student_batch=2,
                     student_revision='a' * 40, pickscore_revision='b' * 40,
                     processor_revision='c' * 40, updates=100, checkpoint_every=25)
        self.cfg = cfg
        self.prompts = [row['prompt'] for row in comparisons[:64]]
        (self.source / 'train-prompts.jsonl').write_text(
            ''.join(json.dumps({'prompt': prompt}) + '\n' for prompt in self.prompts))
        write_json(self.source / 'resolved-config.json', cfg.to_dict())
        request = dict(config={'seed': cfg.seed}, train_pairs=64, eval_pairs=8,
                       eval_samples=2, updates=100, precision='fp16',
                       manifest=str(self.manifest), images='/', max_rows=100000,
                       allow_unlabeled=True)
        write_json(self.source / 'request.json', request)
        write_json(data / 'selection.json', dict(
            request=dict(train_pairs=64, eval_pairs=8, seed=cfg.seed,
                         manifest_sha256=variant.digest(self.manifest),
                         dataset='local manifest', dataset_revision=None,
                         generator_prefix='stable-diffusion-xl', max_rows=100000,
                         allow_unlabeled=True),
            manifest_sha256=checksum, counts={'train': 64, 'heldout': 8},
        ))
        spec = protocol(cfg, self.prompts)
        write_json(self.source / 'protocol.json', spec)
        write_json(self.source / 'geometry-report.json', dict(
            rank=64, feature_dimension=80, train_comparisons=64, heldout_comparisons=8,
            comparison_manifest_sha256=checksum, preprocessing=spec['preprocess']))
        models = [(cfg.student_model, cfg.student_revision), (cfg.pickscore_model, cfg.pickscore_revision),
                  (cfg.pickscore_processor, cfg.processor_revision)]
        write_json(self.source / 'prepared-models.json', [dict(model=model, revision=revision,
                   snapshot=f'/shared/cache/snapshots/{revision}') for model, revision in models])
        mask = torch.arange(72) < 64
        features = torch.arange(72 * 2 * 80, dtype=torch.float32).reshape(72, 2, 80)
        gradients, scores = features / 1000, features[:, :, 0]
        roots = torch.eye(64).expand(72, -1, -1).clone()
        torch.save(dict(features=features, gradients=gradients, scores=scores,
                        roots=roots, train_mask=mask), self.source / 'comparison-features.pt')
        torch.save(dict(protocol=spec, protocol_hash=fingerprint(spec),
                        U=torch.eye(80)[:, :64], teacher_features=features[mask],
                        teacher_scores=scores[mask], gradients=gradients[mask],
                        root=roots[mask]), self.source / 'geometry.pt')
        for stage in ('geometry', 'train', 'evaluate', 'report'):
            (self.source / f'{stage}.complete').touch()
            (self.source / f'{stage}.log').write_text('old source stage log\n')
        write_json(self.source / 'status.json', {'status': 'complete'})
        for name in ('train.jsonl', 'amp-retries.jsonl', 'evaluation.jsonl', 'summary.json',
                     'train-config.json', 'latest-checkpoint.txt'):
            (self.source / name).write_text('old source training state\n')
        checkpoint = self.source / 'checkpoint-000100'
        checkpoint.mkdir()
        (checkpoint / 'training-state.pt').write_bytes(b'never copy optimizer state')

    def snapshot(self, root=None):
        root = self.source if root is None else root
        return {str(path.relative_to(root)): variant.digest(path)
                for path in root.rglob('*') if path.is_file()}

    def test_creation_copies_only_frozen_inputs_and_preserves_source(self):
        before = self.snapshot()
        variant.create_variant(self.source, self.output)
        bundle = variant.validate_variant(self.output)
        variant.validate_tensor_banks(self.output, bundle)
        self.assertEqual(self.snapshot(), before)
        expected = dict(self.cfg.to_dict(), learning_rate=1e-5, updates=100,
                        output=str(self.output), prompts=str(self.output / 'train-prompts.jsonl'))
        self.assertEqual(bundle['config'].to_dict(), expected)
        self.assertEqual(bundle['protocol'], protocol(self.cfg, self.prompts))
        for name in ('geometry.pt', 'comparison-features.pt', 'data/comparisons.jsonl',
                     'data/selection.json', 'prepared-models.json'):
            self.assertEqual(variant.digest(self.output / name), before[name])
        for name in ('train.complete', 'evaluate.complete', 'report.complete', 'checkpoint-000100',
                     'latest-checkpoint.txt', 'train.jsonl', 'amp-retries.jsonl', 'summary.json', 'train.log'):
            self.assertFalse((self.output / name).exists(), name)
        self.assertTrue((self.output / 'geometry.complete').is_file())
        self.assertEqual(json.loads((self.output / 'status.json').read_text())['status'], 'ready_for_training')
        # The original manifest may be removed after the fork: its bytes are pinned locally.
        self.manifest.unlink()
        variant.validate_variant(self.output)
        copied_image = self.output / 'data/images/0-0.jpg'
        copied_image.write_bytes(b'changed copy')
        self.assertEqual(self.snapshot(), before)
        with self.assertRaisesRegex(ValueError, 'Frozen variant input changed'):
            variant.validate_variant(self.output)

    def test_shared_inputs_link_only_immutable_banks_and_images(self):
        before = self.snapshot()
        variant.create_variant(self.source, self.output, link_inputs=True)
        variant.validate_variant(self.output)
        for name in ('geometry.pt', 'comparison-features.pt', 'data/images/0-0.jpg'):
            self.assertEqual((self.source/name).stat().st_ino, (self.output/name).stat().st_ino)
        for name in ('resolved-config.json', 'data/comparisons.jsonl'):
            self.assertNotEqual((self.source/name).stat().st_ino, (self.output/name).stat().st_ino)
        self.assertFalse((self.output/'checkpoint-000100').exists())
        # Removing a variant's link must not remove or alter the source bank.
        (self.output/'geometry.pt').unlink()
        self.assertEqual(self.snapshot(), before)

    def test_shared_inputs_copy_safely_across_filesystems(self):
        with patch.object(variant.os, 'link', side_effect=OSError(errno.EXDEV, 'cross-device')):
            variant.create_variant(self.source, self.output, link_inputs=True)
        variant.validate_variant(self.output)
        for name in ('geometry.pt', 'data/images/0-0.jpg'):
            self.assertNotEqual((self.source/name).stat().st_ino, (self.output/name).stat().st_ino)
            self.assertEqual(variant.digest(self.source/name), variant.digest(self.output/name))

    def test_create_runs_with_standard_library_only(self):
        result = subprocess.run([sys.executable, '-S', str(variant.REPO / 'cluster/fork_training.py'),
                                 'create', '--source', str(self.source), '--output', str(self.output),
                                 '--learning-rate', '0.00002', '--updates', '75',
                                 '--preservation-weight', '0.01', '--gradient-steps', '30'],
                                capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        cfg = Config.load(self.output / 'resolved-config.json')
        self.assertEqual((cfg.learning_rate, cfg.updates), (2e-5, 75))
        self.assertEqual(cfg.preservation_weight, .01)
        self.assertEqual(cfg.gradient_steps, cfg.student_steps)
        self.assertEqual(variant.validate_variant(self.output)['request']['config']['preservation_weight'], .01)

    def test_preservation_ablation_changes_only_weight_and_preserves_geometry(self):
        variant.create_variant(self.source, self.output)
        before = self.snapshot(self.output)
        destination = self.root / 'lower-preservation'
        variant.create_variant(self.output, destination, preservation_weight=.01)
        old_cfg = Config.load(self.output / 'resolved-config.json')
        bundle = variant.validate_variant(destination)
        variant.validate_tensor_banks(destination, bundle)
        expected = dict(old_cfg.to_dict(), preservation_weight=.01,
                        output=str(destination), prompts=str(destination / 'train-prompts.jsonl'))
        self.assertEqual(bundle['config'].to_dict(), expected)
        self.assertEqual(bundle['protocol'], protocol(old_cfg, self.prompts))
        metadata = json.loads((destination / 'training-variant.json').read_text())
        self.assertEqual(metadata['changes'], {'preservation_weight': {'before': 1., 'after': .01}})
        for name in ('geometry.pt', 'comparison-features.pt', 'data/comparisons.jsonl',
                     'prepared-models.json', 'protocol.json'):
            self.assertEqual(variant.digest(destination / name), before[name])
        self.assertEqual(self.snapshot(self.output), before)
        self.assertFalse((destination / 'latest-checkpoint.txt').exists())

        # A subsequent variant must inherit .01 rather than reset it to Config's default.
        inherited = self.root / 'inherited-preservation'
        variant.create_variant(destination, inherited)
        self.assertEqual(variant.validate_variant(inherited)['config'].preservation_weight, .01)
        self.assertEqual(json.loads((inherited / 'training-variant.json').read_text())['changes'], {})

    def test_preservation_zero_valid_and_invalid_weights_do_not_create_directories(self):
        before = self.snapshot()
        nested = self.root / 'not-created' / 'variant'
        for weight in (float('nan'), float('inf'), -float('inf'), -.01, True, False):
            with self.subTest(weight=weight), self.assertRaisesRegex(ValueError, 'preservation_weight'):
                variant.create_variant(self.source, nested, preservation_weight=weight)
            self.assertFalse(nested.parent.exists())
        variant.create_variant(self.source, self.output, preservation_weight=0.)
        self.assertEqual(variant.validate_variant(self.output)['config'].preservation_weight, 0.)
        self.assertEqual(self.snapshot(), before)

    def test_larger_student_problem_keeps_geometry_and_targets_fixed(self):
        before = self.snapshot()
        variant.create_variant(self.source, self.output, student_batch=4,
                               teacher_batch=2, accumulation_steps=8)
        bundle = variant.validate_variant(self.output)
        variant.validate_tensor_banks(self.output, bundle)
        self.assertEqual(bundle['config'].student_batch, 4)
        self.assertEqual(bundle['config'].teacher_batch, 2)
        self.assertEqual(bundle['config'].accumulation_steps, 8)
        self.assertEqual(bundle['protocol'], protocol(self.cfg, self.prompts))
        self.assertEqual(variant.digest(self.output/'geometry.pt'), before['geometry.pt'])
        self.assertEqual(self.snapshot(), before)
        with self.assertRaisesRegex(ValueError, 'exceeds the frozen'):
            variant.create_variant(self.source, self.root/'invalid-bank', teacher_batch=4)
        self.assertFalse((self.root/'invalid-bank').exists())

    def test_full_gradient_variant_preserves_strict_geometry_and_receipts(self):
        from distillation.numerics import run_with_numerics
        self.cfg.strict_numerics = True
        self.cfg.precision = 'fp32'
        self.cfg.student_steps = 10
        write_json(self.source / 'resolved-config.json', self.cfg.to_dict())
        request = json.loads((self.source / 'request.json').read_text())
        request['precision'] = 'fp32'
        write_json(self.source / 'request.json', request)
        spec = protocol(self.cfg, self.prompts)
        write_json(self.source / 'protocol.json', spec)
        bank = torch.load(self.source / 'geometry.pt', weights_only=True)
        bank.update(protocol=spec, protocol_hash=fingerprint(spec))
        torch.save(bank, self.source / 'geometry.pt')
        write_json(self.source / 'geometry-integrity.json', dict(sha256={
            name: variant.digest(self.source / name)
            for name in ('geometry.pt', 'comparison-features.pt', 'data/comparisons.jsonl')}))
        run_with_numerics(self.cfg, 'geometry', lambda: None)
        before = self.snapshot()
        variant.create_variant(self.source, self.output, gradient_steps=10,
                               learning_rate=self.cfg.learning_rate)
        bundle = variant.validate_variant(self.output)
        variant.validate_tensor_banks(self.output, bundle)
        self.assertTrue(bundle['config'].strict_numerics)
        self.assertEqual(bundle['config'].gradient_steps, 10)
        self.assertEqual(bundle['config'].precision, 'fp32')
        self.assertEqual(bundle['protocol'], spec)
        self.assertNotIn('gradient_steps', spec)
        metadata = json.loads((self.output / 'training-variant.json').read_text())
        self.assertEqual(metadata['changes'], {'gradient_steps': {'before': 8, 'after': 10}})
        for name in ('geometry.pt', 'comparison-features.pt', 'geometry-integrity.json',
                     'numerics-geometry.json', 'protocol.json'):
            self.assertEqual(variant.digest(self.output / name), before[name])
        self.assertEqual(self.snapshot(), before)
        self.assertFalse((self.output / 'latest-checkpoint.txt').exists())

    def test_invalid_gradient_cutoff_never_creates_variant(self):
        before = self.snapshot()
        for cutoff in (0, -1, 1.5, True, self.cfg.student_steps + 1):
            with self.subTest(cutoff=cutoff), self.assertRaisesRegex(ValueError, 'gradient_steps'):
                variant.create_variant(self.source, self.output, gradient_steps=cutoff)
            self.assertFalse(self.output.exists())
        self.assertEqual(self.snapshot(), before)

    def test_existing_output_and_invalid_settings_never_modify_inputs(self):
        before = self.snapshot()
        for rate, updates in [(0, 100), (float('nan'), 100), (float('inf'), 100),
                              (-1e-5, 100), (True, 100), (1e-5, 0), (1e-5, 1.5), (1e-5, True)]:
            with self.subTest(rate=rate, updates=updates), self.assertRaises(ValueError):
                variant.create_variant(self.source, self.output, rate, updates)
            self.assertFalse(self.output.exists())
        self.output.mkdir()
        with self.assertRaises(FileExistsError):
            variant.create_variant(self.source, self.output)
        self.assertEqual(list(self.output.iterdir()), [])
        self.assertEqual(self.snapshot(), before)

    def test_missing_inputs_protocol_data_and_model_pin_mismatches_fail_closed(self):
        cases = [('geometry.complete', None), ('comparison-features.pt', None),
                 ('prepared-models.json', None), ('protocol.json', '{}'),
                 ('data/comparisons.jsonl', 'changed\n'), ('data/images/0-0.jpg', 'changed'),
                 ('prepared-models.json', '[]')]
        for name, replacement in cases:
            path = self.source / name
            original = path.read_bytes()
            try:
                if replacement is None:
                    path.unlink()
                else:
                    path.write_text(replacement)
                with self.subTest(name=name), self.assertRaises(ValueError):
                    variant.create_variant(self.source, self.output)
                self.assertFalse(self.output.exists())
            finally:
                path.write_bytes(original)

    def test_balanced_fork_requires_receipt_before_creating_destination(self):
        self.cfg.geometry_anchors = 'balanced'
        write_json(self.source/'resolved-config.json', self.cfg.to_dict())
        write_json(self.source/'protocol.json', protocol(self.cfg, self.prompts))
        before = self.snapshot()
        with self.assertRaisesRegex(ValueError, 'Missing required integrity receipt'):
            variant.create_variant(self.source, self.output)
        self.assertFalse(self.output.exists())
        self.assertEqual(self.snapshot(), before)

    def test_copy_failure_leaves_no_half_prepared_output(self):
        before = self.snapshot()
        with patch.object(variant.shutil, 'copyfile', side_effect=OSError('copy interrupted')):
            with self.assertRaisesRegex(OSError, 'copy interrupted'):
                variant.create_variant(self.source, self.output)
        self.assertFalse(self.output.exists())
        self.assertEqual(self.snapshot(), before)

    def test_tensor_preflight_rejects_wrong_embedded_protocol_and_teacher_features(self):
        variant.create_variant(self.source, self.output)
        bundle = variant.validate_variant(self.output)
        path = self.output / 'geometry.pt'
        geometry = torch.load(path, weights_only=True)
        original_hash = geometry['protocol_hash']
        geometry['protocol_hash'] = 'wrong'
        torch.save(geometry, path)
        with self.assertRaisesRegex(ValueError, 'embedded protocol'):
            variant.validate_tensor_banks(self.output, bundle)
        geometry['protocol_hash'] = original_hash
        geometry['teacher_features'][0, 0, 0] += 1
        torch.save(geometry, path)
        with self.assertRaisesRegex(ValueError, 'banks disagree: features'):
            variant.validate_tensor_banks(self.output, bundle)

    def test_standard_main_accepts_fork_request_and_resumes_failed_evaluation(self):
        before = self.snapshot()
        variant.create_variant(self.source, self.output, preservation_weight=.01)
        arguments = variant.experiment_arguments(self.output)
        launched = []

        def stage_process(command, **kwargs):
            stage = command[command.index('--stage') + 1]
            launched.append(stage)
            failed = stage == 'evaluate' and launched.count('evaluate') == 1
            return Mock(stdout=io.StringIO('stage output\n'), wait=Mock(return_value=int(failed)))

        with contextlib.redirect_stdout(io.StringIO()), \
                patch.object(sys, 'argv', ['experiment', *arguments]), \
                patch('huggingface_hub.HfApi', side_effect=AssertionError('Unexpected online API call')), \
                patch.object(experiment, 'prepare_model_cache', side_effect=AssertionError('Unexpected download')), \
                patch.object(experiment.torch.cuda, 'is_available', return_value=True), \
                patch.object(experiment.torch.cuda, 'get_device_name', return_value='test GPU'), \
                patch.object(experiment.torch.cuda, 'get_device_properties', return_value=Mock(total_memory=48 * 2**30)), \
                patch.object(experiment.platform, 'platform', return_value='test platform'), \
                patch.object(experiment.importlib.metadata, 'version', return_value='test'), \
                patch.object(experiment.subprocess, 'Popen', side_effect=stage_process):
            with self.assertRaisesRegex(RuntimeError, 'evaluate failed'):
                experiment.main()
            self.assertEqual(launched, ['train', 'evaluate'])
            self.assertTrue((self.output / 'train.complete').exists())
            self.assertFalse((self.output / 'evaluate.complete').exists())
            # Mutable training status/markers are deliberately outside the frozen hash list.
            variant.validate_variant(self.output)
            experiment.main()
        self.assertEqual(launched, ['train', 'evaluate', 'evaluate', 'report'])
        self.assertEqual(read_status(self.output), 'complete')
        self.assertEqual(self.snapshot(), before)

    def test_runner_forces_offline_and_blocks_concurrent_writers(self):
        import fcntl
        variant.create_variant(self.source, self.output)
        output = io.StringIO()
        with contextlib.redirect_stdout(output), \
                patch.object(variant.subprocess, 'call', return_value=7) as run:
            self.assertEqual(variant.run_variant(self.output), 7)
        self.assertIn('preservation_weight=1', output.getvalue())
        command = run.call_args.args[0]
        self.assertEqual(command[:4], [sys.executable, '-u', '-m', 'distillation.experiment'])
        self.assertIn('--resume', command)
        self.assertNotIn('--prepare-only', command)
        environment = run.call_args.kwargs['env']
        self.assertEqual(environment['HF_HUB_OFFLINE'], '1')
        self.assertEqual(environment['HF_DATASETS_OFFLINE'], '1')
        with (self.output / '.training-variant.lock').open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            with patch.object(variant.subprocess, 'call') as run:
                with self.assertRaisesRegex(RuntimeError, 'already running'):
                    variant.run_variant(self.output)
            run.assert_not_called()

    def test_runner_benchmark_cap_preserves_full_budget_and_frozen_inputs(self):
        variant.create_variant(self.source, self.output, updates=1250, gradient_steps=10)
        before = self.snapshot(self.output)
        with contextlib.redirect_stdout(io.StringIO()), \
                patch.object(variant.subprocess, 'call', return_value=0) as run:
            self.assertEqual(variant.run_variant(self.output, stop_after_updates=20), 0)
        command = run.call_args.args[0]
        self.assertEqual(command[command.index('--updates') + 1], '1250')
        self.assertEqual(command[command.index('--stop-after-updates') + 1], '20')
        self.assertIn('--resume', command)
        self.assertNotIn('--stage', command)
        after = self.snapshot(self.output)
        after.pop('.training-variant.lock')
        self.assertEqual(after, before)
        self.assertEqual(variant.validate_variant(self.output)['config'].updates, 1250)
        with contextlib.redirect_stdout(io.StringIO()), \
                patch.object(variant.subprocess, 'call', return_value=0) as run:
            variant.run_variant(self.output)
        self.assertNotIn('--stop-after-updates', run.call_args.args[0])

    def test_benchmark_cap_rejects_invalid_values_before_execution(self):
        variant.create_variant(self.source, self.output, updates=1250)
        for cap in (0, -1, 1.5, True, 1251):
            with self.subTest(cap=cap), \
                    patch.object(variant, 'validate_tensor_banks') as tensors, \
                    patch.object(variant.subprocess, 'call') as run:
                with self.assertRaisesRegex(ValueError, 'stop_after_updates'):
                    variant.run_variant(self.output, stop_after_updates=cap)
                tensors.assert_not_called()
                run.assert_not_called()


def read_status(output):
    return json.loads((output / 'status.json').read_text())['status']


if __name__ == '__main__':
    unittest.main()
