import base64
from copy import deepcopy
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

from distillation import public_banks as banks


def metadata(prompt, start, images=4, shard='data/train-0.parquet'):
    return [dict(caption=prompt, has_label=True, label_0=1.0, label_1=0.0,
                 model_0='stable-diffusion-xl-beta-a', model_1='stable-diffusion-xl-beta-a',
                 image_0_uid=f'{prompt}-{i}', image_1_uid=f'{prompt}-{i + 1}',
                 _source=dict(shard=shard, row=start + i // 2, shard_size=1000))
            for i in range(0, images, 2)]


def picture(color):
    from PIL import Image
    stream = io.BytesIO()
    Image.new('RGB', (4, 4), color).save(stream, format='PNG')
    return stream.getvalue()


class PublicBankSelectionTests(unittest.TestCase):
    def settings(self, **changes):
        result = dict(train_prompts=2, eval_prompts=1, min_teacher_images=2,
                      max_teacher_images=4, seed=9)
        result.update(changes)
        return result

    def test_rank_capped_richness_then_randomize_split_without_reward_selection(self):
        rows = metadata('a', 0, 8) + metadata('b', 4, 4) + metadata('c', 6, 4) + metadata('poor', 8, 2)
        selected, pairs, report = banks.select_banks(rows, **self.settings())
        self.assertEqual({row['prompt_key'] for row in selected}, {'a', 'b', 'c'})
        self.assertEqual([len(row['images']) for row in selected], [4, 4, 4])
        self.assertEqual(report['counts_by_split'], {'train': 2, 'heldout': 1})
        self.assertEqual(report['scanned_rows'], len(rows))
        self.assertFalse(report['image_validation_performed'])
        self.assertTrue(all(set(pair['uids']) <= {im['uid'] for row in selected for im in row['images']} for pair in pairs))
        reversed_result = banks.select_banks(reversed(rows), **self.settings())
        self.assertEqual((selected, pairs, report), reversed_result)

    def test_global_uid_exclusion_includes_other_prompts_and_other_model_labels(self):
        rows = metadata('a', 0, 6) + metadata('b', 3, 6) + metadata('c', 6, 4)
        shared = deepcopy(rows[0])
        shared['caption'] = 'unselected prompt'
        shared['_source']['row'] = 50
        shared['image_1_uid'] = 'unrelated'
        conflict = deepcopy(rows[3])
        conflict['model_0'] = 'stable-diffusion-v1-5'
        conflict['_source']['row'] = 51
        rows += [shared, conflict]
        selected, _, report = banks.select_banks(rows, **self.settings())
        all_uids = {im['uid'] for row in selected for im in row['images']}
        self.assertNotIn('a-0', all_uids)
        self.assertNotIn('b-0', all_uids)
        self.assertEqual(report['excluded_cross_prompt_or_model_conflict_uids'], 2)

    def test_normalized_prompt_grouping_pair_labels_and_exclusion(self):
        rows = metadata(' A  PROMPT ', 0, 2) + metadata('a prompt', 1, 2) + metadata('b', 2, 4)
        rows[0]['has_label'] = False
        rows[0]['label_0'] = rows[0]['label_1'] = .5
        selected, pairs, _ = banks.select_banks(rows, **self.settings(train_prompts=1, eval_prompts=0),
                                                excluded_prompt_keys={'b'})
        self.assertEqual(selected[0]['prompt_key'], 'a prompt')
        self.assertEqual(len(selected[0]['images']), 4)
        self.assertEqual(len(pairs), 2)
        unlabeled = next(p for p in pairs if not p['has_label'])
        self.assertEqual((unlabeled['label_0'], unlabeled['label_1']), (.5, .5))
        self.assertEqual(banks.normalized('  Ａ\tPrompt  '), 'a prompt')

    def test_insufficient_and_invalid_requests_fail(self):
        with self.assertRaisesRegex(ValueError, 'Only 1 eligible'):
            banks.select_banks(metadata('a', 0), **self.settings())
        for changes in ({'train_prompts': 0}, {'min_teacher_images': 1},
                        {'min_teacher_images': 8}, {'seed': True}, {'eval_prompts': -1}):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                banks.select_banks([], **self.settings(**changes))
        with self.assertRaisesRegex(ValueError, 'columns'):
            banks.select_banks([{}], **self.settings())

    def test_final_test_separate_split(self):
        rows = sum((metadata(str(i), i * 2) for i in range(4)), [])
        selected, _, report = banks.select_banks(rows, **self.settings(test_prompts=1))
        self.assertEqual(report['counts_by_split'], {'train': 2, 'heldout': 1, 'finaltest': 1})
        self.assertEqual(len({row['prompt_key'] for row in selected}), 4)


class PublicBankMaterializationTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        rows = metadata('a', 0, 4) + metadata('b', 2, 4)
        self.selected, self.pairs, _ = banks.select_banks(rows, train_prompts=1, eval_prompts=1,
                min_teacher_images=2, max_teacher_images=4)

    def tearDown(self):
        self.tmp.cleanup()

    def make_receipts(self, duplicate_within=False, duplicate_across=False):
        receipts = {}
        i = 0
        for group_i, bank in enumerate(self.selected):
            for item_i, item in enumerate(bank['images']):
                color = (i * 20, 30, 40)
                if duplicate_within and item_i == 1:
                    color = (group_i * 4 * 20, 30, 40)
                if duplicate_across and item_i == 0:
                    color = (255, 0, 0)
                receipts[item['uid']] = banks.store_image(self.root, item, base64.b64encode(picture(color)).decode())
                i += 1
        return receipts

    def test_materialized_manifest_is_unlabeled_variable_and_preserves_pairs(self):
        receipts = self.make_receipts(duplicate_within=True)
        path = banks.finalize_manifest(self.root, self.selected, self.pairs, receipts, 'plan-hash', 2)
        rows = list(banks.read_jsonl(path))
        self.assertEqual([len(row['images']) for row in rows], [3, 3])
        self.assertTrue(all(row['winner'] is None and row['label'] is None for row in rows))
        self.assertTrue(all((self.root / 'data' / name).exists() for row in rows for name in row['images']))
        self.assertTrue(all(row['provenance']['plan_sha256'] == 'plan-hash' for row in rows))
        report = json.loads((self.root / 'materialization-report.json').read_text())
        self.assertEqual(report['status'], 'complete')
        self.assertEqual(len(report['rejected_images']), 2)
        selected_uids = {uid for row in rows for uid in row['uids']}
        self.assertTrue(all(set(pair['uids']) <= selected_uids for pair in banks.read_jsonl(self.root / 'data/original-pairs.jsonl')))

    def test_all_cross_prompt_pixel_collisions_removed_from_both_splits(self):
        receipts = self.make_receipts(duplicate_across=True)
        path = banks.finalize_manifest(self.root, self.selected, self.pairs, receipts, 'plan-hash', 2)
        rows = list(banks.read_jsonl(path))
        self.assertFalse(set(rows[0]['decoded_hashes']) & set(rows[1]['decoded_hashes']))
        self.assertEqual([len(row['images']) for row in rows], [3, 3])
        report = json.loads((self.root / 'materialization-report.json').read_text())
        self.assertEqual({r['reason'] for r in report['rejected_images']}, {'cross_prompt_decoded_pixels'})

    def test_below_minimum_fails_without_publishing_complete_manifest(self):
        receipts = self.make_receipts(duplicate_within=True)
        with self.assertRaisesRegex(ValueError, 'fell below'):
            banks.finalize_manifest(self.root, self.selected, self.pairs, receipts, 'plan-hash', 4)
        self.assertFalse((self.root / 'data/comparisons.jsonl').exists())
        self.assertEqual(json.loads((self.root / 'materialization-report.json').read_text())['status'], 'insufficient_decoded_images')

    def test_image_resume_checks_bytes_decoded_pixels_and_planned_source(self):
        receipts = self.make_receipts()
        item = self.selected[0]['images'][0]
        receipt = receipts[item['uid']]
        banks.validate_image_receipt(self.root, receipt, item)
        changed = deepcopy(item)
        changed['locator']['row'] += 1
        with self.assertRaisesRegex(ValueError, 'planned source'):
            banks.validate_image_receipt(self.root, receipt, changed)
        (self.root / 'data' / receipt['path']).write_bytes(b'different')
        with self.assertRaisesRegex(ValueError, 'hash changed'):
            banks.validate_image_receipt(self.root, receipt, item)

    def test_final_test_not_published_in_training_manifest(self):
        self.selected[1]['split'] = 'finaltest'
        receipts = self.make_receipts()
        path = banks.finalize_manifest(self.root, self.selected, self.pairs, receipts, 'plan-hash', 2)
        self.assertEqual(len(list(banks.read_jsonl(path))), 1)
        self.assertEqual(len(list(banks.read_jsonl(self.root / 'data/finaltest.jsonl'))), 1)


class RangeTransferTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def test_budget_is_persistent_conservative_and_identity_bound(self):
        budget = banks.TransferBudget(self.root / 'transfer.json', 20, 'plan')
        budget.reserve(8)
        resumed = banks.TransferBudget(self.root / 'transfer.json', 30, 'plan')
        self.assertEqual(resumed.used, 8)
        resumed.reserve(20)
        with self.assertRaisesRegex(ValueError, 'budget exceeded'):
            resumed.reserve(3)
        with self.assertRaisesRegex(ValueError, 'another plan'):
            banks.TransferBudget(self.root / 'transfer.json', 40, 'different')

    def response(self, status, content_range, data=b'abcd'):
        response = Mock()
        response.status_code = status
        response.headers = {'Content-Range': content_range}
        response.raw = io.BytesIO(data)
        response.__enter__ = Mock(return_value=response)
        response.__exit__ = Mock(return_value=False)
        return response

    def test_refuses_full_file_fallback_without_reading_body(self):
        response = self.response(200, None)
        response.raw = Mock()
        budget = banks.TransferBudget(self.root / 'transfer.json', 100, 'plan')
        with patch('requests.Session') as session:
            session.return_value.get.return_value = response
            with banks.RangeFile({'path': 'data/train-0.parquet', 'size': 100}, budget) as stream:
                with self.assertRaisesRegex(ValueError, 'non-exact HTTP range'):
                    stream.read(4)
        response.raw.read.assert_not_called()
        self.assertEqual(budget.used, 4)

    def test_correct_range_cached_metadata_does_not_recharge_budget(self):
        response = self.response(206, 'bytes 10-13/100')
        budget = banks.TransferBudget(self.root / 'transfer.json', 100, 'plan')
        with patch('requests.Session') as session:
            session.return_value.get.return_value = response
            with banks.RangeFile({'path': 'data/train-0.parquet', 'size': 100}, budget) as stream:
                stream.seek(10)
                self.assertEqual(stream.read(4), b'abcd')
                stream.seek(11)
                self.assertEqual(stream.read(2), b'bc')
                with self.assertRaises(ValueError):
                    stream.seek(-1)
        self.assertEqual(budget.used, 4)
        session.return_value.get.assert_called_once()

    def test_wrong_content_range_or_oversized_request_is_refused(self):
        response = self.response(206, 'bytes 0-3/101')
        budget = banks.TransferBudget(self.root / 'transfer.json', 100, 'plan')
        with patch('requests.Session') as session:
            session.return_value.get.return_value = response
            with banks.RangeFile({'path': 'data/train-0.parquet', 'size': 100}, budget, max_range_bytes=8) as stream:
                with self.assertRaisesRegex(ValueError, 'oversized'):
                    stream.read(9)
                with self.assertRaisesRegex(ValueError, 'non-exact'):
                    stream.read(4)
        self.assertEqual(budget.used, 4)

    def test_active_materialization_lock_rejects_second_writer(self):
        with banks.materialization_lock(self.root):
            with self.assertRaisesRegex(ValueError, 'Another process'):
                with banks.materialization_lock(self.root):
                    pass

    def test_source_index_requires_every_pinned_training_shard(self):
        path = self.root / 'index.json'
        items = [dict(path=f'data/train-{i:05d}-of-00645-abc.parquet', size=100) for i in range(645)]
        path.write_text(json.dumps(items))
        self.assertEqual(len(banks.source_items(path)), 645)
        path.write_text(json.dumps(items[:-1]))
        with self.assertRaisesRegex(ValueError, 'complete 645-shard'):
            banks.source_items(path)

    def test_public_discovery_publishes_only_complete_pinned_indices(self):
        path = self.root / 'public-index.json'
        shards = [Mock(path=f'data/train-{i:05d}-of-00645-abc.parquet', size=i+1) for i in range(645)]
        with patch('huggingface_hub.HfApi') as hub:
            listing = hub.return_value.list_repo_tree
            listing.return_value = shards[:-1]
            with self.assertRaisesRegex(ValueError, 'complete 645-shard'):
                banks.fetch_source_index(path)
            self.assertFalse(path.exists())
            listing.return_value = [Mock(path='data/test.parquet', size=100), *reversed(shards)]
            self.assertEqual(banks.fetch_source_index(path), path)
            self.assertEqual(banks.source_items(path)[0]['size'], 1)
            hub.assert_called_with(token=False)
            listing.assert_called_with(banks.DATASET, repo_type='dataset', revision=banks.REVISION, path_in_repo='data')
            original = path.read_bytes()
            shards[0].size += 1
            with self.assertRaisesRegex(ValueError, 'Existing index differs'):
                banks.fetch_source_index(path)
            self.assertEqual(path.read_bytes(), original)


class PublicBankParquetIntegrationTests(unittest.TestCase):
    def test_selected_columns_materialize_then_resume_without_source_reads(self):
        try:
            import pyarrow as pa
            import pyarrow.parquet as pq
        except ImportError:
            self.skipTest('PyArrow is optional for pure selection tests')
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / 'source.parquet'
            output = root / 'bank'
            output.mkdir()
            rows = metadata('a', 0, 4) + metadata('b', 2, 4)
            for i, row in enumerate(rows):
                row['jpg_0'] = base64.b64encode(picture((i * 30, 1, 2))).decode()
                row['jpg_1'] = base64.b64encode(picture((i * 30, 3, 4))).decode()
            pq.write_table(pa.Table.from_pylist([{k: v for k, v in row.items() if k != '_source'} for row in rows]),
                           source, row_group_size=2)
            selected, pairs, report = banks.select_banks(rows, train_prompts=1, eval_prompts=1,
                                                        min_teacher_images=2, max_teacher_images=4)
            item = dict(path='data/train-0.parquet', size=source.stat().st_size)
            banks.write_jsonl(output / 'banks-plan.jsonl', selected)
            banks.write_jsonl(output / 'original-pairs-plan.jsonl', pairs)
            banks.atomic_json(output / 'source-index.json', [item])
            report['files'] = {name: banks.file_sha(output / name) for name in
                               ('banks-plan.jsonl', 'original-pairs-plan.jsonl', 'source-index.json')}
            banks.atomic_json(output / 'plan-report.json', report)
            with patch.object(banks, 'source_items', return_value=[item]), \
                    patch.object(banks, 'RangeFile', side_effect=lambda *_: source.open('rb')) as reader:
                receipts = banks.materialize(output, max_transfer_gib=1, download_only=True)
                self.assertTrue(receipts.is_dir())
                self.assertFalse((output / 'data/comparisons.jsonl').exists())
                self.assertEqual(reader.call_count, 1)
                finalized = banks.finalize_cached(output, root / 'post-decode', min_teacher_images=2)
                self.assertEqual([len(row['images']) for row in banks.read_jsonl(finalized)], [4, 4])
                manifest = banks.materialize(output, max_transfer_gib=1)
                self.assertEqual(reader.call_count, 1)
                result = list(banks.read_jsonl(manifest))
                self.assertEqual([len(row['images']) for row in result], [4, 4])
                reader.reset_mock()
                self.assertEqual(banks.materialize(output, max_transfer_gib=1), manifest)
                reader.assert_not_called()
            # A metadata cache/source mismatch is a hard error, not a dropped image.
            changed_output = root / 'changed-bank'
            changed_output.mkdir()
            for filename in ('banks-plan.jsonl', 'original-pairs-plan.jsonl', 'source-index.json', 'plan-report.json'):
                (changed_output / filename).write_bytes((output / filename).read_bytes())
            rows[0]['image_0_uid'] = 'unexpected-remote-uid'
            pq.write_table(pa.Table.from_pylist([{k: v for k, v in row.items() if k != '_source'} for row in rows]),
                           source, row_group_size=2)
            with patch.object(banks, 'source_items', return_value=[item]), \
                    patch.object(banks, 'RangeFile', side_effect=lambda *_: source.open('rb')):
                with self.assertRaisesRegex(ValueError, 'Remote source metadata differs'):
                    banks.materialize(changed_output, max_transfer_gib=1)


if __name__ == '__main__':
    unittest.main()
