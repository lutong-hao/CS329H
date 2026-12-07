from copy import deepcopy
from contextlib import redirect_stdout
import hashlib
import io
import json
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from distillation.config import Config, protocol
from distillation.public_banks import atomic_json, file_sha, read_jsonl, write_jsonl
from distillation.subset_public_banks import prepare_subset


class SubsetPublicBanksTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name).resolve()
        self.source = self.root / 'parent'
        self.output = self.root / 'subset'
        (self.source / 'data/images').mkdir(parents=True)
        cfg = Config(teacher_source='cached_comparisons', teacher_model='cached SDXL-family image sets',
            variable_teacher_samples=True, geometry_anchors='balanced_fill', geometry_anchor_total=8,
            teacher_samples=4, anchors_per_source=2, teacher_batch=4, student_batch=4,
            min_teacher_samples=2, ot_sample_policy='match_teacher', rank=2,
            teacher_image_policy='student_resolution', student_resolution=256,
            precision='fp32', strict_numerics=True, student_steps=10, gradient_steps=10,
            seed=329, accumulation_steps=2, updates=2, checkpoint_every=200,
            output=str(self.source), prompts=str(self.source / 'train-prompts.jsonl'))
        rows = []
        for split, count in (('train', 4), ('heldout', 2)):
            for i in range(count):
                key = f'{split} prompt {i}'
                blobs = [f'{key} image {j}'.encode() for j in range(2)]
                checksums = [hashlib.sha256(b).hexdigest() for b in blobs]
                images = [f'images/{sha}.jpg' for sha in checksums]
                for name, blob in zip(images, blobs):
                    (self.source / 'data' / name).write_bytes(blob)
                rows.append(dict(prompt=key, prompt_key=key, split=split,
                    images=images, image_sha256=checksums, decoded_hashes=checksums,
                    uids=[f'{key}:{j}' for j in range(2)],
                    generators=['stable-diffusion-xl-beta'] * 2, winner=None,
                    source='pinned-public-dataset', provenance={'revision': 'source'}))
        rows.sort(key=lambda r: (r['split'] != 'train', hashlib.sha256(r['prompt_key'].encode()).hexdigest()))
        self.rows = [dict(row, prompt_id=i) for i, row in enumerate(rows)]
        self.manifest = self.source / 'data/comparisons.jsonl'
        write_jsonl(self.manifest, self.rows)
        cfg.comparison_manifest_sha256 = cfg.teacher_revision = file_sha(self.manifest)
        self.cfg = cfg
        atomic_json(self.source / 'resolved-config.json', cfg.to_dict())
        write_jsonl(self.source / 'train-prompts.jsonl', [{'prompt': r['prompt']} for r in self.rows[:4]])
        atomic_json(self.source / 'prepared-models.json', [{'model': 'pinned', 'revision': 'abc'}])
        atomic_json(self.source / 'protocol.json', protocol(cfg, [r['prompt'] for r in self.rows[:4]]))
        request = dict(config=cfg.to_dict(), train_pairs=4, eval_pairs=2, eval_samples=4,
            updates=2, precision='fp32', manifest=str(self.manifest), images=str(self.source / 'data'),
            max_rows=1000000, allow_unlabeled=True)
        atomic_json(self.source / 'request.json', request)
        selection_request = dict(train_pairs=4, eval_pairs=2, seed=329,
            manifest_sha256=file_sha(self.manifest), dataset='local manifest', dataset_revision=None,
            generator_prefix='stable-diffusion-xl', max_rows=1000000, allow_unlabeled=True,
            teacher_samples=4, variable_teacher_samples=True, min_teacher_samples=2)
        atomic_json(self.source / 'data/selection.json', dict(request=selection_request,
            counts={'train': 4, 'heldout': 2}, manifest_sha256=file_sha(self.manifest)))
        self.preset = self.root / 'subset-config.json'
        preset = cfg.to_dict()
        preset.update(output=str(self.output), prompts=str(self.output / 'train-prompts.jsonl'), updates=1)
        atomic_json(self.preset, preset)
        self.transfer = Mock(return_value={'reused_prompts': 2})

    def prepare(self, **kwargs):
        module = SimpleNamespace(transfer_anchor_cache=self.transfer)
        with patch.dict(sys.modules, {'distillation.anchor_cache_transfer': module}):
            return prepare_subset(self.source, self.output, self.preset, train_prompts=2,
                                  source_stopped=True, **kwargs)

    def test_preserves_train_prefix_and_all_development_without_copying_training(self):
        (self.source / 'geometry.pt').write_bytes(b'old geometry')
        (self.source / 'checkpoint-000020').mkdir()
        report = self.prepare()
        rows = list(read_jsonl(self.output / 'data/comparisons.jsonl'))
        self.assertEqual([r['prompt'] for r in rows], [r['prompt'] for r in self.rows[:2] + self.rows[4:]])
        self.assertEqual([r['prompt_id'] for r in rows], list(range(4)))
        for new, old in zip(rows, self.rows[:2] + self.rows[4:]):
            self.assertEqual(dict(new, prompt_id=old['prompt_id']), old)
            for name in new['images']:
                self.assertEqual(os.stat(self.output / 'data' / name).st_ino,
                                 os.stat(self.source / 'data' / name).st_ino)
        self.assertEqual(report['counts_by_split'], {'train': 2, 'heldout': 2})
        self.assertEqual(report['updates'], 1)
        self.assertFalse((self.output / 'geometry.pt').exists())
        self.assertFalse((self.output / 'checkpoint-000020').exists())
        self.transfer.assert_called_once_with(self.source, self.output, {0: 0, 1: 1, 4: 2, 5: 3})
        resolved = Config.load(self.output / 'resolved-config.json')
        self.assertEqual(resolved.updates, 1)
        self.assertEqual(resolved.checkpoint_every, 200)
        self.assertEqual(resolved.comparison_manifest_sha256, file_sha(self.output / 'data/comparisons.jsonl'))

    def test_self_manifest_passes_existing_geometry_resume_request_and_data_checks(self):
        self.prepare()
        from distillation.comparisons import data
        from distillation.experiment import requested_settings
        new_manifest = self.output / 'data/comparisons.jsonl'
        args = SimpleNamespace(config=self.preset, train_pairs=2, eval_pairs=2, eval_samples=4,
            updates=1, precision='fp32', manifest=new_manifest, images=self.output / 'data',
            max_rows=1000000, allow_unlabeled=True)
        self.assertEqual(requested_settings(args), json.loads((self.output / 'request.json').read_text()))
        returned = data(self.output, 2, 2, new_manifest, self.output / 'data', seed=329,
            max_rows=1000000, allow_unlabeled=True, teacher_samples=4,
            variable_teacher_samples=True, min_teacher_samples=2)
        self.assertEqual(returned, new_manifest)

    def test_integrated_subset_rebinds_completed_cache_and_preserves_heldout_seed_rules(self):
        import torch
        from distillation.anchor_cache_transfer import _identity
        from distillation.comparisons import _tensor_checksum
        from distillation.config import fingerprint
        # A smaller optimizer prompt batch must not invalidate frozen anchors.
        # Source generation policy remains fixed; only training batching changes.
        preset = json.loads(self.preset.read_text())
        preset.update(accumulation_steps=1, updates=2)
        atomic_json(self.preset, preset)
        source_spec = protocol(self.cfg, [r['prompt'] for r in self.rows[:4]])
        old_caches = {}
        for index in (0, 1, 4):
            values = dict(features=torch.ones(6, 3) * (index + 1),
                          scores=torch.ones(6), gradients=torch.full((6, 3), .5))
            hashes = [fingerprint((index, j)) for j in range(6)]
            cache = dict(identity=_identity(self.cfg, source_spec, self.rows, [6] * 6, index),
                **values, tensor_sha256={key: _tensor_checksum(value) for key, value in values.items()},
                generated_image_sha256=hashes, generated_image_sha256_digest=fingerprint(hashes))
            path = self.source / f'geometry-anchors/original-compact/{index:06d}.pt'
            path.parent.mkdir(parents=True, exist_ok=True)
            torch.save(cache, path)
            old_caches[index] = path.read_bytes()
        report = prepare_subset(self.source, self.output, self.preset, train_prompts=2, source_stopped=True)
        self.assertEqual(report['anchor_cache_transfer']['reused_prompts'], 2)
        self.assertEqual(report['anchor_cache_transfer']['reused_samples'], 12)
        self.assertEqual(report['anchor_cache_transfer']['changed_seed_prompts'], 2)
        self.assertEqual(report['accumulation_steps'], 1)
        self.assertEqual(report['updates'], 2)
        self.assertEqual(Config.load(self.source / 'resolved-config.json').accumulation_steps, 2)
        self.assertEqual(Config.load(self.output / 'resolved-config.json').accumulation_steps, 1)
        for index in (0, 1):
            old_path = self.source / f'geometry-anchors/original-compact/{index:06d}.pt'
            new_path = self.output / f'geometry-anchors/original-compact/{index:06d}.pt'
            self.assertEqual(old_path.read_bytes(), old_caches[index])
            old, new = torch.load(old_path, weights_only=True), torch.load(new_path, weights_only=True)
            torch.testing.assert_close(old['features'], new['features'], rtol=0, atol=0)
            self.assertEqual(old['identity']['seeds'], new['identity']['seeds'])
            self.assertNotEqual(old['identity']['protocol_hash'], new['identity']['protocol_hash'])
        self.assertFalse((self.output / 'geometry-anchors/original-compact/000002.pt').exists())

    def test_development_only_reduction_reuses_completed_training_and_development_anchors(self):
        import torch
        from distillation.anchor_cache_transfer import _identity
        from distillation.comparisons import _tensor_checksum, data
        from distillation.config import fingerprint
        from distillation.experiment import requested_settings
        source_spec = protocol(self.cfg, [r['prompt'] for r in self.rows[:4]])
        preset = json.loads(self.preset.read_text())
        preset['updates'] = 2
        atomic_json(self.preset, preset)
        for index in range(6):
            tensors = dict(features=torch.ones(6, 3) * index,
                           scores=torch.ones(6), gradients=torch.full((6, 3), .5))
            hashes = [fingerprint((index, j)) for j in range(6)]
            cache = dict(identity=_identity(self.cfg, source_spec, self.rows, [6] * 6, index),
                **tensors, tensor_sha256={name: _tensor_checksum(value) for name, value in tensors.items()},
                generated_image_sha256=hashes, generated_image_sha256_digest=fingerprint(hashes))
            path = self.source / f'geometry-anchors/original-compact/{index:06d}.pt'
            path.parent.mkdir(parents=True, exist_ok=True)
            torch.save(cache, path)
        report = prepare_subset(self.source, self.output, self.preset,
                                train_prompts=4, eval_prompts=1, source_stopped=True)
        self.assertEqual(report['counts_by_split'], {'train': 4, 'heldout': 1})
        self.assertTrue(report['training_prompt_bank_unchanged'])
        self.assertTrue(report['all_selected_prompt_ids_preserved'])
        self.assertEqual(report['updates'], 2)
        self.assertEqual(report['anchor_cache_transfer']['reused_prompts'], 5)
        self.assertEqual(report['anchor_cache_transfer']['changed_seed_prompts'], 0)
        self.assertEqual(list(read_jsonl(self.output / 'data/comparisons.jsonl')), self.rows[:5])
        self.assertEqual((self.output / 'train-prompts.jsonl').read_bytes(),
                         (self.source / 'train-prompts.jsonl').read_bytes())
        for index in range(5):
            original = torch.load(self.source / f'geometry-anchors/original-compact/{index:06d}.pt', weights_only=True)
            copied = torch.load(self.output / f'geometry-anchors/original-compact/{index:06d}.pt', weights_only=True)
            self.assertEqual(original['identity']['seeds'], copied['identity']['seeds'])
            torch.testing.assert_close(original['features'], copied['features'], rtol=0, atol=0)
        self.assertFalse((self.output / 'geometry-anchors/original-compact/000005.pt').exists())
        manifest = self.output / 'data/comparisons.jsonl'
        args = SimpleNamespace(config=self.preset, train_pairs=4, eval_pairs=1, eval_samples=4,
            updates=2, precision='fp32', manifest=manifest, images=self.output / 'data',
            max_rows=1000000, allow_unlabeled=True)
        self.assertEqual(requested_settings(args), json.loads((self.output / 'request.json').read_text()))
        self.assertEqual(data(self.output, 4, 1, manifest, self.output / 'data', seed=329,
            max_rows=1000000, allow_unlabeled=True, teacher_samples=4,
            variable_teacher_samples=True, min_teacher_samples=2), manifest)

    def test_development_reduction_rejects_increases_invalid_counts_and_noop(self):
        for train, evaluation in ((4, 2), (5, 1), (4, 3), (4, 0), (4, -1), (4, True), (4, 1.0)):
            with self.subTest(train=train, eval=evaluation), self.assertRaises(ValueError):
                prepare_subset(self.source, self.output, self.preset,
                                train_prompts=train, eval_prompts=evaluation, source_stopped=True)
        self.assertFalse(self.output.exists())

    def test_refuses_active_source_existing_destination_and_nondivisible_count(self):
        with self.assertRaisesRegex(ValueError, 'Stop the parent'):
            prepare_subset(self.source, self.output, self.preset, train_prompts=2)
        with self.assertRaisesRegex(ValueError, 'divisible'):
            prepare_subset(self.source, self.output, self.preset, train_prompts=3, source_stopped=True)
        self.output.mkdir()
        with self.assertRaisesRegex(ValueError, 'already exists'):
            self.prepare()

    def test_refuses_changed_sampling_policy_and_source_hashes(self):
        preset = json.loads(self.preset.read_text())
        preset['student_resolution'] = 512
        atomic_json(self.preset, preset)
        with self.assertRaisesRegex(ValueError, 'changes student_resolution'):
            self.prepare()
        self.manifest.write_text(self.manifest.read_text() + '\n')
        with self.assertRaisesRegex(ValueError, 'manifest checksum'):
            self.prepare()

    def test_refuses_changed_image_and_publishes_failed_status(self):
        (self.source / 'data' / self.rows[0]['images'][0]).write_bytes(b'changed image')
        with self.assertRaisesRegex(ValueError, 'image checksum'):
            self.prepare()
        status = json.loads((self.output / 'status.json').read_text())
        self.assertEqual(status['status'], 'failed')
        self.assertFalse((self.output / 'materialization-report.json').exists())

    def test_no_image_copy_or_external_symlink_fallback(self):
        with patch('distillation.subset_public_banks.os.link', side_effect=OSError('cross device')):
            with self.assertRaisesRegex(ValueError, 'same filesystem'):
                self.prepare()
        self.assertEqual(list((self.output / 'data/images').iterdir()), [])

    def test_1000_and_2000_subsets_keep_all_500_development_prompts_and_exact_budgets(self):
        # Exercise real manifest/request/config creation at the intended sizes.
        # Image linking and cache transfer are covered separately with real files.
        # Here image bytes are unnecessary; this checks the full prompt selection,
        # contiguous ID remapping, quota binding, and update budgets.
        rows = []
        for split, count in (('train', 5000), ('heldout', 500)):
            for index in range(count):
                key = f'{split} prompt {index:05d}'
                hashes = [hashlib.sha256(f'{key}:{j}'.encode()).hexdigest() for j in range(2)]
                rows.append(dict(prompt=key, prompt_key=key, split=split,
                    images=[f'images/{h}.jpg' for h in hashes], image_sha256=hashes,
                    decoded_hashes=hashes, uids=[f'{key}:{j}' for j in range(2)],
                    generators=['stable-diffusion-xl-beta'] * 2, winner=None))
        rows.sort(key=lambda r: (r['split'] != 'train', hashlib.sha256(r['prompt_key'].encode()).hexdigest()))
        rows = [dict(row, prompt_id=i) for i, row in enumerate(rows)]
        write_jsonl(self.manifest, rows)
        self.cfg.accumulation_steps = 8
        self.cfg.updates = 625
        self.cfg.comparison_manifest_sha256 = self.cfg.teacher_revision = file_sha(self.manifest)
        atomic_json(self.source / 'resolved-config.json', self.cfg.to_dict())
        write_jsonl(self.source / 'train-prompts.jsonl', [{'prompt': r['prompt']} for r in rows[:5000]])
        source_request = json.loads((self.source / 'request.json').read_text())
        source_request.update(config=self.cfg.to_dict(), train_pairs=5000, eval_pairs=500, updates=625)
        atomic_json(self.source / 'request.json', source_request)
        source_selection = json.loads((self.source / 'data/selection.json').read_text())
        source_selection['request'].update(train_pairs=5000, eval_pairs=500,
            manifest_sha256=self.cfg.comparison_manifest_sha256)
        source_selection.update(counts={'train': 5000, 'heldout': 500},
            manifest_sha256=self.cfg.comparison_manifest_sha256)
        atomic_json(self.source / 'data/selection.json', source_selection)
        for count in (1000, 2000):
            with self.subTest(train_prompts=count):
                accumulation_steps = 4 if count == 1000 else 8
                expected_updates = count // accumulation_steps
                destination = self.root / f'subset-{count}'
                preset = self.root / f'config-{count}.json'
                settings = self.cfg.to_dict()
                settings.update(output=str(destination), prompts=str(destination / 'train-prompts.jsonl'),
                                accumulation_steps=accumulation_steps, updates=expected_updates)
                atomic_json(preset, settings)
                transfer = Mock(return_value={'reused_prompts': count})
                module = SimpleNamespace(transfer_anchor_cache=transfer)
                with patch.dict(sys.modules, {'distillation.anchor_cache_transfer': module}), \
                     patch('distillation.subset_public_banks._link_verified') as link, redirect_stdout(io.StringIO()):
                    report = prepare_subset(self.source, destination, preset,
                                            train_prompts=count, source_stopped=True)
                self.assertEqual(report['counts_by_split'], {'train': count, 'heldout': 500})
                self.assertEqual(report['updates'], expected_updates)
                self.assertEqual(report['accumulation_steps'], accumulation_steps)
                selected = list(read_jsonl(destination / 'data/comparisons.jsonl'))
                self.assertEqual([r['prompt'] for r in selected[:count]], [r['prompt'] for r in rows[:count]])
                self.assertEqual([r['prompt'] for r in selected[count:]], [r['prompt'] for r in rows[5000:]])
                mapping = transfer.call_args.args[2]
                self.assertEqual({i: mapping[i] for i in range(count)}, {i: i for i in range(count)})
                self.assertEqual({i: mapping[i] for i in range(5000, 5500)},
                                 {i: i - 5000 + count for i in range(5000, 5500)})
                self.assertEqual(link.call_count, 2 * (count + 500))
                resolved = Config.load(destination / 'resolved-config.json')
                self.assertEqual(resolved.updates, expected_updates)
                self.assertEqual(resolved.accumulation_steps, accumulation_steps)
                self.assertEqual(resolved.checkpoint_every, 200)
                request = json.loads((destination / 'request.json').read_text())
                self.assertEqual((request['train_pairs'], request['eval_pairs'], request['updates']),
                                 (count, 500, expected_updates))
                self.assertEqual(request['config']['accumulation_steps'], accumulation_steps)
                self.assertEqual(Config.load(self.source / 'resolved-config.json').accumulation_steps, 8)
                if count == 1000:
                    for development in (200, 250):
                        with self.subTest(development=development):
                            reduced = self.root / f'subset-1000-dev{development}'
                            reduced_config = self.root / f'config-1000-dev{development}.json'
                            reduced_settings = dict(settings, output=str(reduced),
                                                    prompts=str(reduced / 'train-prompts.jsonl'))
                            atomic_json(reduced_config, reduced_settings)
                            transfer.reset_mock()
                            with patch.dict(sys.modules, {'distillation.anchor_cache_transfer': module}), \
                                 patch('distillation.subset_public_banks._link_verified'), redirect_stdout(io.StringIO()):
                                reduced_report = prepare_subset(destination, reduced, reduced_config,
                                    train_prompts=1000, eval_prompts=development, source_stopped=True)
                            self.assertEqual(reduced_report['counts_by_split'],
                                             {'train': 1000, 'heldout': development})
                            self.assertEqual(reduced_report['updates'], 250)
                            self.assertEqual(reduced_report['accumulation_steps'], 4)
                            self.assertTrue(reduced_report['training_prompt_bank_unchanged'])
                            self.assertTrue(reduced_report['all_selected_prompt_ids_preserved'])
                            retained_count = 1000 + development
                            self.assertEqual(list(read_jsonl(reduced / 'data/comparisons.jsonl')),
                                             selected[:retained_count])
                            self.assertEqual(transfer.call_args.args[2], {i: i for i in range(retained_count)})
                            saved_request = json.loads((reduced / 'request.json').read_text())
                            self.assertEqual((saved_request['train_pairs'], saved_request['eval_pairs']),
                                             (1000, development))

    def test_public1k_preset_preserves_all_scientific_settings(self):
        configs = Path(__file__).resolve().parents[1] / 'distillation/configs'
        one = Config.load(configs / 'public1k64-inputs-256-min14-fp32.json')
        two = Config.load(configs / 'public2k64-inputs-256-min14-fp32.json')
        changed = {name for name, value in one.to_dict().items() if value != getattr(two, name)}
        self.assertEqual(changed, {'output', 'prompts', 'accumulation_steps'})
        self.assertEqual((one.updates, one.accumulation_steps, one.checkpoint_every), (250, 4, 200))
        self.assertEqual((two.updates, two.accumulation_steps, two.checkpoint_every), (250, 8, 200))
        self.assertEqual(one.output, 'output/public1k64-inputs-256-min14-fp32')
        self.assertEqual(one.prompts, one.output + '/train-prompts.jsonl')

    def test_development_subset_presets_change_only_paths_from_the_1000_training_plan(self):
        configs = Path(__file__).resolve().parents[1] / 'distillation/configs'
        parent = Config.load(configs / 'public1k64-inputs-256-min14-fp32.json')
        for development in (200, 250):
            with self.subTest(development=development):
                basename = f'public1k64-inputs-256-min14-dev{development}-fp32'
                reduced = Config.load(configs / (basename + '.json'))
                changed = {name for name, value in reduced.to_dict().items() if value != getattr(parent, name)}
                self.assertEqual(changed, {'output', 'prompts'})
                self.assertEqual((reduced.updates, reduced.accumulation_steps, reduced.checkpoint_every), (250, 4, 200))
                self.assertEqual(reduced.output, 'output/' + basename)
                self.assertEqual(reduced.prompts, reduced.output + '/train-prompts.jsonl')


if __name__ == '__main__':
    unittest.main()
