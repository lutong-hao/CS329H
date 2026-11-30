import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest

import torch
from PIL import Image

from distillation.comparisons import data, preference_agreement, rows
from distillation.import_generated import MODEL, digest, import_generated


class GeneratedImportTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.train = self.make_run('train', 10)
        self.validation = self.make_run('validation', 100)
        self.output = self.root / 'imported'

    def make_run(self, split, color_start):
        root = self.root / f'teacher_{split}'
        root.mkdir()
        metadata = []
        for prompt in range(2):
            for sample in range(3):
                name = f'{split}-{prompt}-{sample}.png'
                color = color_start + prompt * 3 + sample
                Image.new('RGB', (4, 4), (color, color * 2 % 256, color * 3 % 256)).save(root / name)
                metadata.append(dict(file_name=name, text=f'{split} prompt {prompt}',
                    prompt_id=f'{split}-{prompt}', split=split, seed=color, sample_index=sample,
                    model_role='teacher', model_id=MODEL, model_revision='a' * 40,
                    lora_sha256=None, image_sha256=digest(root / name), nsfw_content_detected=None))
        run = dict(schema_version=1, status='complete', expected_samples=6, completed_samples=6,
            selected_prompts=2, split=split, model=dict(role='teacher', id=MODEL,
                requested_revision='main', resolved_revision='a' * 40), lora=None,
            generation=dict(samples_per_prompt=3, num_inference_steps=30, height=1024, width=1024))
        (root / 'run.json').write_text(json.dumps(run))
        self.write_rows(root / 'metadata.jsonl', metadata)
        return root

    def write_rows(self, path, values):
        path.write_text(''.join(json.dumps(row) + '\n' for row in values))

    def import_manifest(self):
        with contextlib.redirect_stdout(io.StringIO()):
            return import_generated(self.train, self.validation, self.output)

    def test_completed_runs_import_only_first_two_without_copying_or_labels(self):
        manifest = self.import_manifest()
        pairs = rows(manifest)
        self.assertEqual([row['split'] for row in pairs], ['train', 'train', 'heldout', 'heldout'])
        self.assertEqual(len(pairs), 4)
        self.assertTrue(all(row['label'] is None for row in pairs))
        self.assertEqual({path.name for path in self.output.iterdir()}, {'manifest.jsonl', 'provenance.json'})
        for pair in pairs:
            self.assertEqual(len(pair['images']), 3)
            self.assertTrue(all(Path(path).is_absolute() and Path(path).is_file() for path in pair['images']))
            self.assertEqual(pair['provenance']['sample_indices'], [0, 1, 2])
            self.assertEqual(pair['provenance']['model']['resolved_revision'], 'a' * 40)
            source = Path(pair['provenance']['source_run'])
            self.assertEqual(pair['provenance']['run_sha256'], digest(source / 'run.json'))
            self.assertEqual(pair['provenance']['metadata_sha256'], digest(source / 'metadata.jsonl'))
            self.assertEqual(pair['image_sha256'], [digest(path) for path in pair['images']])
        provenance = json.loads((self.output / 'provenance.json').read_text())
        self.assertEqual(provenance['sources']['train']['unused_images'], 0)
        self.assertEqual(provenance['manifest_sha256'], digest(manifest))

    def test_selected_image_checksum_is_verified_before_publishing(self):
        records = rows(self.train / 'metadata.jsonl')
        records[0]['image_sha256'] = '0' * 64
        self.write_rows(self.train / 'metadata.jsonl', records)
        with self.assertRaisesRegex(ValueError, 'SHA256 mismatch'):
            self.import_manifest()
        self.assertFalse(self.output.exists())

    def test_train_validation_normalized_prompt_overlap_is_rejected(self):
        records = rows(self.validation / 'metadata.jsonl')
        for row in records[:3]:
            row['text'] = '  TRAIN  prompt 0  '
        self.write_rows(self.validation / 'metadata.jsonl', records)
        with self.assertRaisesRegex(ValueError, 'prompts overlap'):
            self.import_manifest()

    def test_train_validation_prompt_id_overlap_is_rejected(self):
        records = rows(self.validation / 'metadata.jsonl')
        for row in records[:3]:
            row['prompt_id'] = 'train-0'
        self.write_rows(self.validation / 'metadata.jsonl', records)
        with self.assertRaisesRegex(ValueError, 'prompts overlap'):
            self.import_manifest()

    def test_cross_split_duplicate_pixels_are_rejected_even_with_different_ids(self):
        train_row = rows(self.train / 'metadata.jsonl')[0]
        records = rows(self.validation / 'metadata.jsonl')
        destination = self.validation / records[0]['file_name']
        destination.write_bytes((self.train / train_row['file_name']).read_bytes())
        records[0]['image_sha256'] = digest(destination)
        self.write_rows(self.validation / 'metadata.jsonl', records)
        with self.assertRaisesRegex(ValueError, 'pixels overlap'):
            self.import_manifest()

    def test_completed_teacher_identity_split_and_revision_are_required(self):
        path = self.validation / 'run.json'
        original = json.loads(path.read_text())
        cases = [dict(original, status='running'), dict(original, split='test'),
                 dict(original, completed_samples=5),
                 dict(original, model={**original['model'], 'id': 'a-different-model'})]
        for invalid in cases:
            with self.subTest(invalid=invalid):
                path.write_text(json.dumps(invalid))
                with self.assertRaises(ValueError):
                    self.import_manifest()
        path.write_text(json.dumps({**original, 'model': {**original['model'], 'resolved_revision': 'b' * 40}}))
        records = rows(self.validation / 'metadata.jsonl')
        for row in records:
            row['model_revision'] = 'b' * 40
        self.write_rows(self.validation / 'metadata.jsonl', records)
        with self.assertRaisesRegex(ValueError, 'revisions differ'):
            self.import_manifest()

    def test_partial_import_can_retry_but_published_manifest_is_not_overwritten(self):
        self.output.mkdir()
        (self.output / 'manifest.tmp').write_text('interrupted')
        (self.output / 'provenance.json').write_text('{}')
        manifest = self.import_manifest()
        before = manifest.read_bytes()
        with self.assertRaisesRegex(ValueError, 'already exists'):
            self.import_manifest()
        self.assertEqual(manifest.read_bytes(), before)

    def test_unlabeled_data_requires_opt_in_and_preserves_original_splits_and_provenance(self):
        manifest = self.import_manifest()
        with self.assertRaisesRegex(ValueError, 'Insufficient eligible'):
            data(self.root / 'no-opt-in', 2, 2, manifest, '/')
        selected = rows(data(self.root / 'run', 2, 2, manifest, '/', seed=17, allow_unlabeled=True))
        original = {row['prompt']: row for row in rows(manifest)}
        for row in selected:
            self.assertIsNone(row['winner'])
            self.assertEqual(row['split'], original[row['prompt']]['split'])
            self.assertEqual(row['source'], 'generated_sdxl_1.0')
            self.assertEqual(row['provenance'], original[row['prompt']]['provenance'])
        selection = json.loads((self.root / 'run/data/selection.json').read_text())
        self.assertEqual(selection['labeled_counts'], {'train': 0, 'heldout': 0})
        self.assertTrue(selection['request']['allow_unlabeled'])
        with self.assertRaisesRegex(ValueError, 'Cached data selection changed'):
            data(self.root / 'run', 2, 2, manifest, '/', seed=17, allow_unlabeled=False)

    def test_missing_label_is_not_an_opt_in_null_label(self):
        manifest = self.import_manifest()
        records = rows(manifest)
        for row in records:
            del row['label']
        self.write_rows(manifest, records)
        with self.assertRaisesRegex(ValueError, 'Insufficient eligible'):
            data(self.root / 'missing-label', 2, 2, manifest, '/', allow_unlabeled=True)
        with self.assertRaisesRegex(ValueError, 'requires a local'):
            data(self.root / 'remote', 2, 2, allow_unlabeled=True)

    def test_mixed_or_test_splits_are_not_silently_reassigned(self):
        manifest = self.import_manifest()
        original = rows(manifest)
        for split in (None, 'test'):
            records = [dict(row) for row in original]
            if split is None:
                del records[0]['split']
            else:
                records[0]['split'] = split
            self.write_rows(manifest, records)
            with self.assertRaisesRegex(ValueError, 'splits must be present'):
                data(self.root / f'bad-split-{split}', 2, 2, manifest, '/', allow_unlabeled=True)

    def test_data_rechecks_source_hash_after_import(self):
        manifest = self.import_manifest()
        image = Path(rows(manifest)[0]['images'][0])
        Image.new('RGB', (4, 4), (255, 255, 255)).save(image)
        with self.assertRaisesRegex(ValueError, 'Source image checksum'):
            data(self.root / 'changed-image', 2, 2, manifest, '/', allow_unlabeled=True)

    def test_preference_agreement_excludes_unlabeled_pairs_and_reports_null(self):
        scores = torch.tensor([[2., 1.], [1., 9.], [0., 1.], [2., 2.]])
        comparisons = [{'winner': winner} for winner in (0, None, 1, None)]
        result = preference_agreement(comparisons, scores, [True, True, False, False])
        self.assertEqual(result['train_labeled_comparisons'], 1)
        self.assertEqual(result['heldout_labeled_comparisons'], 1)
        self.assertEqual(result['train_pickscore_preference_accuracy'], 1.)
        self.assertEqual(result['heldout_pickscore_preference_accuracy'], 1.)
        result = preference_agreement([{'winner': None}] * 4, scores, [True, True, False, False])
        self.assertIsNone(result['train_pickscore_preference_accuracy'])
        self.assertIsNone(result['heldout_pickscore_preference_accuracy'])
        self.assertEqual(result['train_labeled_comparisons'], 0)


if __name__ == '__main__':
    unittest.main()
