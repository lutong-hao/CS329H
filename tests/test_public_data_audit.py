import hashlib
import json
from pathlib import Path
import tempfile
import types
import unittest
from unittest.mock import Mock, patch

from distillation.config import Config
from distillation import public_data_audit as audit


class FakeTokenizer:
    def __init__(self, lengths, maximum):
        self.lengths, self.model_max_length = lengths, maximum
        self.calls = []

    def __call__(self, prompts, **kwargs):
        self.calls.append(kwargs)
        return {'input_ids': [list(range(self.lengths[p])) for p in prompts]}


def fixture(root):
    (root / 'data').mkdir()
    rows = []
    for i in range(4):
        rows.append(dict(prompt=f'secret prompt {i}', prompt_key=f'secret prompt {i}',
            prompt_id=i, split='train' if i < 2 else 'heldout', winner=i % 2,
            images=[f'images/{i}-{j}.jpg' for j in range(2)],
            image_sha256=[hashlib.sha256(f'bytes-{i}-{j}'.encode()).hexdigest() for j in range(2)],
            decoded_hashes=[hashlib.sha256(f'pixels-{i}-{j}'.encode()).hexdigest() for j in range(2)],
            uids=[f'uid-{i}-{j}' for j in range(2)],
            generators=['stable-diffusion-xl-beta', 'stable-diffusion-xl-beta']))
    cfg = Config(teacher_source='cached_comparisons', teacher_samples=2, teacher_batch=2,
                 anchors_per_source=2, student_revision='a' * 40,
                 pickscore_revision='b' * 40, processor_revision='c' * 40)
    selection = dict(request=dict(dataset='public/source', dataset_revision='d' * 40,
                    train_pairs=2, eval_pairs=2), counts={'train': 2, 'heldout': 2},
                    labeled_counts={'train': 2, 'heldout': 2},
                    generator_counts={'stable-diffusion-xl-beta': 8})
    save(root, rows, cfg, selection)
    return rows, cfg, selection


def save(root, rows, cfg, selection):
    manifest = root / 'data/comparisons.jsonl'
    manifest.write_text(''.join(json.dumps(row) + '\n' for row in rows))
    cfg.comparison_manifest_sha256 = cfg.teacher_revision = audit.sha(manifest)
    selection['manifest_sha256'] = cfg.comparison_manifest_sha256
    (root / 'resolved-config.json').write_text(json.dumps(cfg.to_dict()))
    (root / 'data/selection.json').write_text(json.dumps(selection))


class PublicDataAuditTests(unittest.TestCase):
    def test_lengths_include_specials_and_use_actual_conditioning_limits(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            rows, _, _ = fixture(root)
            student = FakeTokenizer(dict(zip([r['prompt'] for r in rows], [5, 6, 3, 8])), 5)
            reward = FakeTokenizer(dict(zip([r['prompt'] for r in rows], [77, 78, 80, 4])), 100)
            report = audit.audit(root, tokenizers=(student, reward))
            self.assertEqual(report['selection']['unique_images'], 8)
            self.assertEqual(report['selection']['unique_normalized_prompts'], 4)
            for name in ('student', 'pickscore'):
                stats = report['tokenizers'][name]
                self.assertTrue(stats['includes_special_tokens'])
                for split in ('train', 'heldout'):
                    self.assertEqual(stats['splits'][split]['truncation_fraction'], .5)
            self.assertEqual(report['tokenizers']['pickscore']['effective_max_length'], 77)
            self.assertEqual(report['tokenizers']['pickscore']['declared_model_max_length'], 100)
            self.assertEqual(report['tokenizers']['student']['splits']['train']['token_length_quantiles']['p50'], 5.5)
            self.assertEqual(report['truncation_status_comparison']['train']['fraction'], 0.)
            self.assertEqual(report['truncation_status_comparison']['heldout']['fraction'], 1.)
            self.assertNotIn('secret prompt', json.dumps(report))
            for tokenizer in (student, reward):
                self.assertEqual(tokenizer.calls[0], dict(add_special_tokens=True, truncation=False,
                    padding=False, return_attention_mask=False, verbose=False))

    def test_metadata_tampering_and_cross_split_duplicates_fail(self):
        changes = {
            'prompt': lambda r: r[2].update(prompt=r[0]['prompt'], prompt_key=r[0]['prompt_key']),
            'uids': lambda r: r[2]['uids'].__setitem__(0, r[0]['uids'][0]),
            'pixels': lambda r: r[2]['decoded_hashes'].__setitem__(0, r[0]['decoded_hashes'][0]),
            'images': lambda r: r[2]['images'].__setitem__(0, r[0]['images'][0]),
            'label': lambda r: r[2].update(winner=None),
            'split': lambda r: r[2].update(split='train'),
            'generator': lambda r: r[2]['generators'].__setitem__(0, 'sd1.5'),
        }
        for name, change in changes.items():
            with self.subTest(name=name), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                rows, cfg, selection = fixture(root)
                change(rows)
                save(root, rows, cfg, selection)
                with self.assertRaises(ValueError):
                    audit.selected_bank(root)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fixture(root)
            manifest = root / 'data/comparisons.jsonl'
            manifest.write_text(manifest.read_text() + '\n')
            with self.assertRaisesRegex(ValueError, 'hash'):
                audit.selected_bank(root)

    def test_loaders_are_pinned_local_only_and_never_load_model_weights(self):
        student, reward = object(), object()
        student_loader = Mock(return_value=student)
        processor_loader = Mock(return_value=types.SimpleNamespace(tokenizer=reward))
        module = types.SimpleNamespace(
            CLIPTokenizer=types.SimpleNamespace(from_pretrained=student_loader),
            CLIPProcessor=types.SimpleNamespace(from_pretrained=processor_loader))
        cfg = Config(student_revision='a' * 40, processor_revision='b' * 40)
        with patch.dict('sys.modules', transformers=module):
            self.assertEqual(audit.load_tokenizers(cfg), (student, reward))
        student_loader.assert_called_once_with(cfg.student_model, revision='a' * 40,
            subfolder='tokenizer', local_files_only=True)
        processor_loader.assert_called_once_with(cfg.pickscore_processor, revision='b' * 40,
            use_fast=False, local_files_only=True)

    def test_atomic_report_recomputes_and_preserves_old_report_on_failure(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            output = root / 'nested/report.json'
            with patch.object(audit, 'audit', return_value={'version': 1}) as compute:
                audit.run(root, output)
                compute.assert_called_once_with(root)
            self.assertEqual(json.loads(output.read_text()), {'version': 1})
            with patch.object(audit, 'audit', return_value={'version': 2}):
                audit.run(root, output)
            saved = output.read_bytes()
            with patch.object(audit, 'audit', side_effect=ValueError('invalid selection')):
                with self.assertRaises(ValueError):
                    audit.run(root, output)
            self.assertEqual(output.read_bytes(), saved)
            self.assertEqual(list(output.parent.glob('*.tmp')), [])


if __name__ == '__main__':
    unittest.main()
