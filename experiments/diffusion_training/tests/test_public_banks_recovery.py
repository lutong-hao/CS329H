"""Offline recovery must preserve the selected population and image audit."""
from copy import deepcopy
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from distillation import public_banks as banks


def picture(color):
    from PIL import Image
    stream = io.BytesIO()
    Image.new('RGB', (4, 4), color).save(stream, format='PNG')
    return stream.getvalue()


class CachedPublicBankRecoveryTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name).resolve()
        self.source = self.root / 'original-bank'
        self.destination = self.root / 'finalized-min3'
        self.source.mkdir()
        shard = 'data/train-00000-of-00645-abc.parquet'
        metadata = []
        for prompt in ('a', 'b', 'c'):
            for pair in range(2):
                metadata.append(dict(caption=prompt, has_label=True, label_0=1.0,
                    label_1=0.0, model_0='stable-diffusion-xl-beta-a',
                    model_1='stable-diffusion-xl-beta-a',
                    image_0_uid=f'{prompt}-{2 * pair}', image_1_uid=f'{prompt}-{2 * pair + 1}',
                    _source=dict(shard=shard, row=len(metadata), shard_size=1000)))
        self.selected, self.pairs, plan = banks.select_banks(metadata,
            train_prompts=2, eval_prompts=1, min_teacher_images=4, max_teacher_images=4)
        banks.write_jsonl(self.source / 'banks-plan.jsonl', self.selected)
        banks.write_jsonl(self.source / 'original-pairs-plan.jsonl', self.pairs)
        banks.atomic_json(self.source / 'source-index.json', [dict(path=shard, size=1000)])
        plan['files'] = {name: banks.file_sha(self.source / name) for name in
            ('banks-plan.jsonl', 'original-pairs-plan.jsonl', 'source-index.json')}
        banks.atomic_json(self.source / 'plan-report.json', plan)
        self.plan_sha = banks.file_sha(self.source / 'plan-report.json')
        self.receipts = {}
        for group_i, bank in enumerate(self.selected):
            for image_i, item in enumerate(bank['images']):
                # Both training banks lose one image to cross-prompt duplication;
                # the held-out population and its four images stay unchanged.
                color = ((group_i * 4 + image_i) * 15, 20, 40)
                if bank['split'] == 'train' and image_i == 0:
                    color = (255, 255, 255)
                self.receipts[item['uid']] = banks.store_image(self.source, item, picture(color))
        self.receipt_path = self.source / 'image-receipts' / (Path(shard).stem + '.json')
        self.saved_receipt = dict(plan_sha256=self.plan_sha, complete=True,
            images=list(self.receipts.values()), invalid_images=[])
        banks.atomic_json(self.receipt_path, self.saved_receipt)
        with self.assertRaisesRegex(ValueError, 'fell below 4'):
            banks.finalize_manifest(self.source, self.selected, self.pairs, self.receipts,
                                    self.plan_sha, 4)
        self.assertFalse((self.source / 'data/comparisons.jsonl').exists())
        for target in ('distillation.public_banks.RangeFile', 'socket.create_connection'):
            guard = patch(target, side_effect=AssertionError('Cached recovery attempted network access'))
            self.addCleanup(guard.stop)
            guard.start()

    def recover(self, minimum=3, destination=None):
        return banks.finalize_cached(self.source, destination or self.destination, minimum)

    @staticmethod
    def file_snapshot(root):
        return {str(path.relative_to(root)): path.read_bytes() for path in root.rglob('*')
                if path.is_file() and path.name != '.materialize.lock'}

    def edit_receipt(self, edit):
        value = deepcopy(self.saved_receipt)
        edit(value)
        banks.atomic_json(self.receipt_path, value)

    def assert_recovery_refused(self, message):
        with self.assertRaisesRegex(ValueError, message):
            self.recover()
        self.assertFalse((self.destination / 'data/comparisons.jsonl').exists())

    def test_recovers_offline_without_changing_sources_or_copying_images(self):
        original = self.file_snapshot(self.source)
        manifest = self.recover()
        rows = list(banks.read_jsonl(manifest))
        self.assertEqual([(row['prompt_id'], row['prompt_key'], row['split']) for row in rows],
                         [(row['prompt_id'], row['prompt_key'], row['split']) for row in self.selected])
        self.assertEqual([len(row['images']) for row in rows], [3, 3, 4])
        self.assertEqual(self.file_snapshot(self.source), original)
        self.assertFalse((self.destination / 'data/images').exists())
        report = json.loads((self.destination / 'materialization-report.json').read_text())
        self.assertEqual(report['status'], 'complete')
        self.assertEqual(report['minimum_teacher_images'], 3)
        self.assertEqual(report['counts_by_split'], {'train': 2, 'heldout': 1})
        self.assertEqual(report['image_count'], 10)
        self.assertTrue(report['image_validation_performed'])
        policy = report['finalization_policy']
        self.assertEqual(policy['selection_minimum_teacher_images'], 4)
        self.assertEqual(policy['effective_minimum_teacher_images'], 3)
        self.assertTrue(policy['selected_prompts_unchanged'])
        self.assertEqual(policy['network_image_reads'], 0)
        self.assertEqual(policy['source_plan_sha256'], self.plan_sha)
        self.assertEqual(policy['image_root'], str(self.source / 'data'))
        self.assertEqual(report['image_root'], policy['image_root'])
        self.assertEqual(policy['source_receipts_sha256'], banks.digest(
            {self.receipt_path.name: banks.file_sha(self.receipt_path)}))
        self.assertEqual(json.loads((self.destination / 'finalization-request.json').read_text()), policy)
        source_report = json.loads((self.destination / 'source-materialization-report.json').read_text())
        self.assertEqual(source_report['status'], 'insufficient_decoded_images')
        self.assertEqual(source_report['minimum_teacher_images'], 4)
        for row in rows:
            self.assertEqual(row['provenance']['finalization_policy_sha256'], banks.digest(policy))
            self.assertEqual(row['provenance']['plan_sha256'], self.plan_sha)
            for path, checksum in zip(row['images'], row['image_sha256']):
                self.assertFalse(Path(path).is_absolute())
                self.assertEqual(banks.file_sha(Path(policy['image_root']) / path), checksum)
        self.assertEqual({item['reason'] for item in report['rejected_images']},
                         {'cross_prompt_decoded_pixels'})
        self.assertEqual(len(report['rejected_images']), 2)
        for i, first in enumerate(rows):
            for second in rows[i + 1:]:
                self.assertFalse(set(first['decoded_hashes']) & set(second['decoded_hashes']))
        accepted = {uid for row in rows for uid in row['uids']}
        self.assertTrue(all(set(pair['uids']) <= accepted
            for pair in banks.read_jsonl(self.destination / 'data/original-pairs.jsonl')))
        for name, checksum in report['files'].items():
            self.assertEqual(checksum, banks.file_sha(self.destination / 'data' / name))

    def test_idempotent_recovery_and_explicit_policy_refuses_reused_destination(self):
        manifest = self.recover()
        finalized = self.file_snapshot(self.destination)
        self.assertEqual(self.recover(), manifest)
        self.assertEqual(self.file_snapshot(self.destination), finalized)
        with self.assertRaisesRegex(ValueError, 'settings changed'):
            self.recover(minimum=2)
        self.assertEqual(self.file_snapshot(self.destination), finalized)

    def test_original_minimum_still_fails_without_manifest(self):
        with self.assertRaisesRegex(ValueError, 'fell below 4'):
            self.recover(minimum=4)
        self.assertFalse((self.destination / 'data/comparisons.jsonl').exists())
        report = json.loads((self.destination / 'materialization-report.json').read_text())
        self.assertEqual(report['status'], 'insufficient_decoded_images')

    def test_mutated_image_bytes_are_refused_before_manifest(self):
        receipt = next(iter(self.receipts.values()))
        (self.source / 'data' / receipt['path']).write_bytes(b'changed image bytes')
        self.assert_recovery_refused('image hash changed')

    def test_decoded_hash_and_size_are_revalidated(self):
        for field, wrong in (('decoded_sha256', '0' * 64), ('size', [99, 99])):
            with self.subTest(field=field):
                self.edit_receipt(lambda value: value['images'][0].update({field: wrong}))
                self.assert_recovery_refused('decoded-image receipt changed')

    def test_changed_locator_or_generator_is_refused(self):
        for change in ({'locator': {'shard': 'different', 'row': 0, 'side': 0}},
                       {'generator': 'stable-diffusion-v1-5'}):
            with self.subTest(change=change):
                self.edit_receipt(lambda value: value['images'][0].update(change))
                self.assert_recovery_refused('planned source')

    def test_path_escape_and_unexpected_storage_names_are_refused(self):
        for path in ('../outside.png', '/tmp/outside.png', 'images/other.jpg'):
            with self.subTest(path=path):
                self.edit_receipt(lambda value: value['images'][0].update(path=path))
                self.assert_recovery_refused('storage location')

    def test_image_symlink_escape_is_refused(self):
        receipt = next(iter(self.receipts.values()))
        path = self.source / 'data' / receipt['path']
        outside = self.root / 'outside-image.png'
        outside.write_bytes(path.read_bytes())
        path.unlink()
        path.symlink_to(outside)
        self.assert_recovery_refused('storage location')

    def test_modified_plan_file_is_refused(self):
        path = self.source / 'original-pairs-plan.jsonl'
        path.write_text(path.read_text() + '\n')
        self.assert_recovery_refused('Plan file changed')

    def test_missing_receipt_is_refused(self):
        self.receipt_path.unlink()
        self.assert_recovery_refused('missing receipt')

    def test_incomplete_or_different_plan_receipt_is_refused(self):
        for change in ({'complete': False}, {'plan_sha256': '0' * 64}):
            with self.subTest(change=change):
                self.edit_receipt(lambda value: value.update(change))
                self.assert_recovery_refused('incomplete or belongs to another plan')

    def test_uid_coverage_cannot_omit_add_or_duplicate_images(self):
        def omit(value):
            value['images'].pop()

        def extra(value):
            image = deepcopy(value['images'][0])
            image['uid'] = 'unplanned-image'
            value['images'].append(image)

        def duplicate(value):
            value['images'].append(deepcopy(value['images'][0]))

        def overlap(value):
            image = value['images'][0]
            value['invalid_images'].append(dict(uid=image['uid'], locator=image['locator'], error='bad'))

        for edit in (omit, extra, duplicate, overlap):
            with self.subTest(edit=edit.__name__):
                self.edit_receipt(edit)
                self.assert_recovery_refused('UID coverage')

    def test_invalid_image_locator_must_match_plan(self):
        def wrong_locator(value):
            image = value['images'].pop()
            locator = dict(image['locator'], row=10000)
            value['invalid_images'].append(dict(uid=image['uid'], locator=locator, error='bad'))
        self.edit_receipt(wrong_locator)
        self.assert_recovery_refused('failure locator differs')

    def test_source_or_image_directory_cannot_be_destination(self):
        for destination in (self.source, self.source / 'data' / 'new',
                            self.source / 'image-receipts' / 'new', self.root):
            with self.subTest(destination=destination), self.assertRaisesRegex(ValueError, 'separate finalized output'):
                self.recover(destination=destination)

    def test_nonempty_destination_without_policy_is_refused(self):
        self.destination.mkdir()
        (self.destination / 'keep-me.txt').write_text('existing work')
        self.assert_recovery_refused('nonempty without a finalization request')
        self.assertEqual((self.destination / 'keep-me.txt').read_text(), 'existing work')

    def test_cli_dispatch_requires_explicit_minimum_and_dedicated_output(self):
        with patch.object(banks, 'finalize_cached', return_value=self.destination / 'data/comparisons.jsonl') as recover:
            banks.main(['finalize-cached', '--output', str(self.source),
                        '--finalized-output', str(self.destination), '--min-teacher-images', '3'])
            recover.assert_called_once_with(output=str(self.source),
                finalized_output=str(self.destination), min_teacher_images=3)


if __name__ == '__main__':
    unittest.main()
