"""Changing pixel resolution must reuse the exact population, never old geometry."""
from contextlib import redirect_stdout
import ast
import errno
import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
from PIL import Image

from distillation.config import Config, fingerprint, protocol
from distillation.public_banks import atomic_json, file_sha, write_jsonl
from distillation import prepare_resolution as prep


class PrepareResolutionTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name).resolve()
        self.source, self.output = self.root / 'source', self.root / 'new512'
        (self.source / 'data/images').mkdir(parents=True)
        # Small population exercises byte preservation while production quotas
        # remain an explicit, separately tested 1000/200 constant.
        counts = patch.object(prep, 'SPLIT_COUNTS', {'train': 3, 'heldout': 2})
        counts.start()
        self.addCleanup(counts.stop)
        preset = Path(__file__).parents[1] / 'distillation/configs/public1k64-inputs-256-min14-dev200-fp32.json'
        self.cfg = Config.load(preset)
        self.cfg.output = str(self.source)
        self.cfg.prompts = str(self.source / 'train-prompts.jsonl')
        self.rows = []
        for split, count in (('train', 3), ('heldout', 2)):
            for i in range(count):
                prompt = f'{split} prompt {i}'
                blobs = []
                for j in range(14 + i):
                    buffer = io.BytesIO()
                    Image.new('RGB', (512, 512), (i * 40, j * 8, 100 if split == 'train' else 200)).save(
                        buffer, format='JPEG', quality=100, subsampling=0)
                    blobs.append(buffer.getvalue())
                hashes = [hashlib.sha256(blob).hexdigest() for blob in blobs]
                images = [f'images/{checksum}.jpg' for checksum in hashes]
                for name, blob in zip(images, blobs):
                    (self.source / 'data' / name).write_bytes(blob)
                self.rows.append(dict(prompt=prompt, prompt_key=prompt, split=split,
                    images=images, image_sha256=hashes, decoded_hashes=hashes,
                    uids=[f'{prompt}:{j}' for j in range(len(blobs))],
                    generators=['stable-diffusion-xl-beta'] * len(blobs), winner=None,
                    provenance={'revision': 'original-public-revision'}))
        self.rows.sort(key=lambda row: (row['split'] != 'train', hashlib.sha256(row['prompt_key'].encode()).hexdigest()))
        self.rows = [dict(row, prompt_id=i) for i, row in enumerate(self.rows)]
        self.manifest = self.source / 'data/comparisons.jsonl'
        write_jsonl(self.manifest, self.rows)
        self.cfg.teacher_revision = self.cfg.comparison_manifest_sha256 = file_sha(self.manifest)
        write_jsonl(self.source / 'train-prompts.jsonl', [{'prompt': row['prompt']} for row in self.rows[:3]])
        atomic_json(self.source / 'resolved-config.json', self.cfg.to_dict())
        request = dict(config=self.cfg.to_dict(), train_pairs=3, eval_pairs=2, eval_samples=4,
            updates=250, precision='fp32', manifest=str(self.manifest), images=str(self.source / 'data'),
            max_rows=1000000, allow_unlabeled=True)
        atomic_json(self.source / 'request.json', request)
        atomic_json(self.source / 'data/selection.json', dict(request=dict(train_pairs=3, eval_pairs=2),
            counts={'train': 3, 'heldout': 2}, manifest_sha256=file_sha(self.manifest),
            source_manifest=str(self.manifest), limitations='Original selection limitation retained.'))
        atomic_json(self.source / 'prepared-models.json', [dict(model=model, revision=revision,
            snapshot=f'/cache/{revision}') for model, revision in (
                (self.cfg.student_model, self.cfg.student_revision),
                (self.cfg.pickscore_model, self.cfg.pickscore_revision),
                (self.cfg.pickscore_processor, self.cfg.processor_revision))])
        atomic_json(self.source / 'protocol.json', protocol(self.cfg, [row['prompt'] for row in self.rows[:3]]))
        for name in ('geometry.pt', 'comparison-features.pt', 'geometry.complete',
                     'train.complete', 'checkpoint-000200/training-state.pt',
                     'geometry-anchors/original-compact/000000.pt'):
            path = self.source / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b'old geometry/training must never be transferred')

    def prepare(self, **kwargs):
        with redirect_stdout(io.StringIO()), patch('socket.create_connection', side_effect=AssertionError('Network forbidden')):
            return prep.prepare_resolution(self.source, self.output, **kwargs)

    def snapshot(self):
        return {str(path.relative_to(self.source)): file_sha(path)
                for path in self.source.rglob('*') if path.is_file()}

    def test_exact_population_pins_and_images_reused_without_geometry_or_training(self):
        before = self.snapshot()
        report = self.prepare()
        self.assertEqual(before, self.snapshot())
        for name in ('data/comparisons.jsonl', 'train-prompts.jsonl', 'prepared-models.json'):
            self.assertEqual((self.source / name).read_bytes(), (self.output / name).read_bytes())
        cfg = Config.load(self.output / 'resolved-config.json')
        old, new = self.cfg.to_dict(), cfg.to_dict()
        self.assertEqual({k for k in new if old.get(k) != new[k]},
                         {'student_resolution', 'student_steps', 'gradient_steps', 'lora_active_steps',
                          'checkpoint_every', 'save_original_anchor_pngs', 'min_teacher_samples', 'output', 'prompts'})
        self.assertEqual(cfg.student_resolution, 512)
        self.assertEqual((cfg.student_steps, cfg.gradient_steps, cfg.lora_active_steps), (20, 4, 4))
        self.assertEqual(report['changed_protocol_fields'], ['min_teacher_samples', 'student_resolution',
                                                            'student_steps', 'teacher_input_resolution'])
        self.assertNotEqual(report['source_protocol_sha256'], report['target_protocol_sha256'])
        self.assertFalse(report['geometry_ready'])
        self.assertFalse(report['anchor_cache_transferred'])
        for name in ('geometry.pt', 'comparison-features.pt', 'geometry.complete', 'train.complete',
                     'checkpoint-000200', 'geometry-anchors', 'train.jsonl', 'initial-training-state.pt'):
            self.assertFalse((self.output / name).exists(), name)
        for row in self.rows:
            for name in row['images']:
                self.assertEqual(os.stat(self.source / 'data' / name).st_ino,
                                 os.stat(self.output / 'data' / name).st_ino)
        for name, digest in report['prepared_sha256'].items():
            self.assertEqual(file_sha(self.output / name), digest)

    def test_existing_experiment_request_and_data_resume_accept_generated_contract(self):
        report = self.prepare()
        # Execute the production request/unchanged-data functions without their
        # modules' unrelated tensor-library imports. These early-return paths
        # are CPU metadata checks; this test must also run in a stdlib-only env.
        namespace = dict(Path=Path, json=json, hashlib=hashlib)
        for module, names in [('experiment', {'requested_settings'}), ('comparisons',
                {'sha', 'rows', 'teacher_sample_counts', 'teacher_sample_count', 'data'})]:
            path = Path(__file__).parents[1] / 'distillation' / f'{module}.py'
            tree = ast.parse(path.read_text())
            selected = ast.Module(body=[node for node in tree.body
                if isinstance(node, ast.FunctionDef) and node.name in names], type_ignores=[])
            exec(compile(selected, str(path), 'exec'), namespace)
        request = prep.read_json(self.output / 'request.json')
        args = SimpleNamespace(**{k: request[k] for k in ('train_pairs', 'eval_pairs', 'eval_samples',
            'updates', 'precision', 'max_rows', 'allow_unlabeled')},
            config=self.output / 'resolved-config.json', manifest=self.output / 'data/comparisons.jsonl',
            images=self.output / 'data')
        self.assertEqual(namespace['requested_settings'](args), request)
        # Import/download/reselection helpers are absent: any fallthrough past
        # the verified existing-data path is an error, rather than a mock pass.
        manifest = namespace['data'](self.output, 3, 2, args.manifest, args.images, seed=329,
            max_rows=1000000, allow_unlabeled=True, teacher_samples=32,
            variable_teacher_samples=True, min_teacher_samples=2)
        self.assertEqual(file_sha(manifest), file_sha(self.manifest))
        self.assertEqual(report['geometry_arguments'][-4:], ['--allow-unlabeled', '--resume', '--stop-after', 'geometry'])
        self.assertNotIn('--prepare-only', report['geometry_arguments'])

    def test_capped_selection_is_deterministic_and_preserves_image_metadata(self):
        data = self.source / 'data'
        selected = prep.select_capped_images(self.rows, data, 512, 4)
        self.assertEqual(selected, prep.select_capped_images(self.rows, data, 512, 4))
        self.assertEqual([r['prompt_key'] for r in selected], [r['prompt_key'] for r in self.rows])
        for subset, original in zip(selected, self.rows):
            self.assertEqual(len(subset['images']), 4)
            for j, name in enumerate(subset['images']):
                i = original['images'].index(name)
                for field in ('uids', 'image_sha256', 'decoded_hashes', 'generators'):
                    self.assertEqual(subset[field][j], original[field][i])

    def test_cross_filesystem_fallback_preserves_bytes_without_source_mutation(self):
        before = self.snapshot()
        with patch('distillation.prepare_resolution.os.link', side_effect=OSError(errno.EXDEV, 'different filesystem')):
            report = self.prepare()
        self.assertEqual(before, self.snapshot())
        self.assertEqual(report['image_storage'], {'copy': sum(len(row['images']) for row in self.rows)})
        for row in self.rows:
            for name in row['images']:
                old, new = self.source / 'data' / name, self.output / 'data' / name
                self.assertEqual(old.read_bytes(), new.read_bytes())
                self.assertNotEqual(old.stat().st_ino, new.stat().st_ino)

    def test_tampered_image_fails_without_claiming_preparation_success(self):
        with (self.source / 'data' / self.rows[0]['images'][0]).open('ab') as stream:
            stream.write(b'changed')
        with self.assertRaisesRegex(ValueError, 'checksum changed'):
            self.prepare()
        self.assertEqual(prep.read_json(self.output / 'status.json')['status'], 'failed')
        self.assertFalse((self.output / 'resolution-preparation.json').exists())

    def test_refills_from_larger_pool_and_keeps_smaller_native_banks(self):
        with patch.object(prep, 'SPLIT_COUNTS', {'train': 2, 'heldout': 1}):
            # One undersized image drops the 16-image prompt to 15. Its metadata moves together.
            row = next(r for r in self.rows if r['prompt'] == 'train prompt 2')
            Image.new('RGB', (768, 511)).save(self.source / 'data' / row['images'][0])
            row['provenance']['source_locators'] = list(range(16))
            selected, skipped = prep.select_images(self.rows, self.source / 'data', 512)
            self.assertEqual([r['prompt_id'] for r in selected], [0, 1, 2])
            self.assertEqual([len(r['images']) for r in selected], [15, 15, 15])
            self.assertEqual({r['prompt'] for r in selected}, {'train prompt 1', 'train prompt 2', 'heldout prompt 1'})
            filtered = next(r for r in selected if r['prompt'] == row['prompt'])
            self.assertEqual(filtered['uids'], row['uids'][1:])
            self.assertEqual(filtered['provenance']['source_locators'], list(range(1, 16)))
            self.assertEqual(skipped, {'below_resolution': 1})

    def test_larger_pool_produces_a_self_consistent_reindexed_geometry_request(self):
        with patch.object(prep, 'SPLIT_COUNTS', {'train': 2, 'heldout': 1}):
            report = self.prepare()
        rows = list(prep.read_jsonl(self.output / 'data/comparisons.jsonl'))
        cfg = Config.load(self.output / 'resolved-config.json')
        request = prep.read_json(self.output / 'request.json')
        selection = prep.read_json(self.output / 'data/selection.json')
        self.assertEqual(prep._validate_rows(rows, cfg, selection, request), {'train': 2, 'heldout': 1})
        self.assertEqual(report['teacher_count_histogram'], {'train': {15: 1, 16: 1}, 'heldout': {15: 1}})
        self.assertEqual(cfg.comparison_manifest_sha256, file_sha(self.output / 'data/comparisons.jsonl'))
        self.assertEqual(cfg.teacher_revision, selection['manifest_sha256'])
        self.assertNotEqual(cfg.teacher_revision, self.cfg.teacher_revision)
        self.assertEqual(prep.read_json(self.output / 'protocol.json'),
                         protocol(cfg, [row['prompt'] for row in rows if row['split'] == 'train']))

    def test_refuses_existing_destination_and_source_overlap(self):
        self.output.mkdir()
        sentinel = self.output / 'keep'
        sentinel.write_text('keep')
        with self.assertRaises(FileExistsError):
            self.prepare()
        self.assertEqual(sentinel.read_text(), 'keep')
        with self.assertRaisesRegex(ValueError, 'separate'):
            prep.prepare_resolution(self.source, self.source / 'nested')

    def test_unsafe_source_image_is_rejected_before_linking(self):
        external = self.root / 'outside.jpg'
        external.write_bytes(b'outside')
        (self.source / 'data/images/external.jpg').symlink_to(external)
        with self.assertRaisesRegex(ValueError, 'external'):
            prep.reuse_image(self.source / 'data', self.output / 'data', 'images/external.jpg', file_sha(external))
        with self.assertRaisesRegex(ValueError, 'external'):
            prep.reuse_image(self.source / 'data', self.output / 'data', 'images/../../outside.jpg', file_sha(external))

    def test_changed_scientific_settings_and_model_receipts_fail_before_output(self):
        path = self.source / 'request.json'
        request = prep.read_json(path)
        request['config']['epsilon'] = .25
        atomic_json(path, request)
        with self.assertRaisesRegex(ValueError, 'scientific configurations'):
            self.prepare()
        self.assertFalse(self.output.exists())
        request['config']['epsilon'] = self.cfg.epsilon
        atomic_json(path, request)
        models = prep.read_json(self.source / 'prepared-models.json')
        models[0]['revision'] = 'a' * 40
        atomic_json(self.source / 'prepared-models.json', models)
        with self.assertRaisesRegex(ValueError, 'pinned source models'):
            self.prepare()


class ResolutionProfileTests(unittest.TestCase):
    def test_production_profile_and_preset_preserve_population_and_select_gated_schedule(self):
        self.assertEqual(prep.SPLIT_COUNTS, {'train': 1000, 'heldout': 200})
        configs = Path(__file__).parents[1] / 'distillation/configs'
        old = Config.load(configs / 'public1k64-inputs-256-min14-dev200-fp32.json').to_dict()
        new = Config.load(prep.TARGET_PRESET).to_dict()
        self.assertEqual({key for key in new if old.get(key) != new[key]},
                         {'student_resolution', 'student_steps', 'gradient_steps', 'lora_active_steps',
                          'checkpoint_every', 'save_original_anchor_pngs', 'min_teacher_samples', 'output', 'prompts'})
        self.assertEqual(new['updates'] * new['accumulation_steps'], 1000)

    def test_preparation_import_never_loads_gpu_or_dataset_libraries(self):
        script = "import sys; import distillation.prepare_resolution; assert not {'torch','numpy','datasets','diffusers','huggingface_hub'} & set(sys.modules)"
        subprocess.run([sys.executable, '-c', script], check=True,
                       cwd=Path(__file__).parents[1], capture_output=True, text=True)


if __name__ == '__main__':
    unittest.main()
