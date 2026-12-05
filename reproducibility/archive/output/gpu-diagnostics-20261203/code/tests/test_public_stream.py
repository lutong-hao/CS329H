"""Lifecycle checks with synthetic rows; native Arrow shutdown is not reproduced."""
import importlib
import io
import json
from pathlib import Path
import tempfile
import types
import unittest
from unittest.mock import Mock, patch

from PIL import Image

from distillation import comparisons, public_preflight as preflight, public_stream


class TrackedIterator:
    def __init__(self, rows, on_close=None):
        self.rows = iter(rows)
        self.on_close = on_close
        self.close_count = 0
        self.next_count = 0

    def __iter__(self):
        return self

    def __next__(self):
        self.next_count += 1
        return next(self.rows)

    def close(self):
        self.close_count += 1
        if self.on_close:
            self.on_close()


def paired_rows():
    """Two different images for one prompt in each deterministic split."""
    request = preflight.request_settings(train_pairs=1, eval_pairs=1, max_rows=20)
    prompts = {}
    index = 0
    while len(prompts) != 2:
        prompt = f'Stream lifecycle prompt {index}'
        split = preflight.prompt_split(preflight.normalized(prompt), request)
        prompts.setdefault(split, prompt)
        index += 1
    rows = []
    for index, split in enumerate(('train', 'heldout')):
        prompt = prompts[split]
        blobs = []
        for image_index in range(2):
            output = io.BytesIO()
            Image.new('RGB', (3, 2), (index * 60 + image_index * 20, 10, 30)).save(output, format='PNG')
            blobs.append(output.getvalue())
        rows.append(dict(caption=prompt, has_label=True, label_0=1., label_1=0.,
                         model_0='stable-diffusion-xl-beta-a', model_1='stable-diffusion-xl-beta-b',
                         image_0_uid=f'{split}-0', image_1_uid=f'{split}-1',
                         jpg_0=blobs[0], jpg_1=blobs[1]))
    return rows


class PublicStreamTests(unittest.TestCase):
    def test_loader_disables_prebuffer_without_changing_source_or_shuffle(self):
        dataset = Mock()
        loader = Mock(return_value=dataset)
        options = object()
        scan_options = Mock(return_value=options)
        arrow = types.ModuleType('pyarrow')
        arrow.__path__ = []
        arrow_dataset = types.ModuleType('pyarrow.dataset')
        arrow_dataset.ParquetFragmentScanOptions = scan_options
        arrow.dataset = arrow_dataset
        datasets = types.ModuleType('datasets')
        datasets.load_dataset = loader
        columns = ['caption', 'jpg_0', 'jpg_1']
        with patch.dict('sys.modules', {'datasets': datasets, 'pyarrow': arrow,
                                        'pyarrow.dataset': arrow_dataset}):
            result = public_stream.load_public_stream(
                'example/pinned-data', revision='exact-revision', split='train',
                columns=columns, seed=123, buffer_size=32)
        scan_options.assert_called_once_with(pre_buffer=False)
        loader.assert_called_once_with('example/pinned-data', revision='exact-revision',
                                       split='train', streaming=True, columns=columns,
                                       fragment_scan_options=options)
        dataset.shuffle.assert_called_once_with(seed=123, buffer_size=32)
        self.assertIs(result, dataset.shuffle.return_value)

    def test_import_does_not_require_optional_streaming_dependencies(self):
        with patch.dict('sys.modules', {'datasets': None, 'pyarrow': None, 'pyarrow.dataset': None}):
            importlib.reload(public_stream)

    def test_iterator_closes_after_break_exhaustion_and_exception(self):
        for mode in ('break', 'exhaustion', 'exception'):
            with self.subTest(mode=mode):
                iterator = TrackedIterator([1, 2, 3])
                if mode == 'exception':
                    with self.assertRaisesRegex(RuntimeError, 'consumer failed'):
                        with public_stream.closing_iterator(iterator) as stream:
                            self.assertEqual(next(stream), 1)
                            raise RuntimeError('consumer failed')
                else:
                    with public_stream.closing_iterator(iterator) as stream:
                        for value in stream:
                            if mode == 'break':
                                break
                        self.assertEqual(iterator.close_count, 0)
                self.assertEqual(iterator.close_count, 1)
        with public_stream.closing_iterator([1, 2]) as stream:
            self.assertEqual(list(stream), [1, 2])

    def test_closes_the_iterator_returned_by_iterable(self):
        iterator = TrackedIterator([1, 2])
        iterable = Mock()
        iterable.__iter__ = Mock(return_value=iterator)
        with public_stream.closing_iterator(iterable) as stream:
            self.assertIs(stream, iterator)
            self.assertEqual(next(stream), 1)
        self.assertEqual(iterator.close_count, 1)


class PublicSelectionLifecycleTests(unittest.TestCase):
    def test_quota_cleanup_precedes_publication_and_resume_keeps_identical_manifest(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            manifest = root / 'data/comparisons.jsonl'
            selection = root / 'data/selection.json'

            def before_publish():
                self.assertFalse(manifest.exists())
                self.assertFalse(selection.exists())

            iterator = TrackedIterator(paired_rows(), before_publish)
            with patch.object(comparisons, 'load_public_stream', return_value=iterator) as loader:
                result = comparisons.data(root, 1, 1, max_rows=20)
            self.assertEqual(result, manifest)
            self.assertEqual(iterator.close_count, 1)
            self.assertEqual(iterator.next_count, 2)
            loader.assert_called_once_with(comparisons.DATASET, revision=comparisons.REVISION,
                                           split='train', columns=comparisons.COLUMNS, seed=329, buffer_size=32)
            saved_manifest, saved_selection = manifest.read_bytes(), selection.read_bytes()
            selected = comparisons.rows(manifest)
            self.assertEqual([row['split'] for row in selected], ['train', 'heldout'])
            self.assertEqual([row['prompt_id'] for row in selected], [0, 1])
            self.assertEqual([row['winner'] for row in selected], [0, 0])
            self.assertEqual(len({value for row in selected for value in row['decoded_hashes']}), 4)
            with patch.object(comparisons, 'load_public_stream') as loader:
                self.assertEqual(comparisons.data(root, 1, 1, max_rows=20), manifest)
                loader.assert_not_called()
            self.assertEqual(manifest.read_bytes(), saved_manifest)
            self.assertEqual(selection.read_bytes(), saved_selection)

    def test_selection_closes_on_scan_cap_and_schema_error_without_publishing(self):
        for mode in ('cap', 'schema'):
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as tmp:
                rows = paired_rows() if mode == 'cap' else [{}]
                iterator = TrackedIterator(rows)
                error = ValueError if mode == 'cap' else KeyError
                with patch.object(comparisons, 'load_public_stream', return_value=iterator):
                    with self.assertRaises(error):
                        comparisons.data(tmp, 1, 1, max_rows=1)
                self.assertEqual(iterator.close_count, 1)
                self.assertFalse((Path(tmp) / 'data/comparisons.jsonl').exists())
                self.assertFalse((Path(tmp) / 'data/selection.json').exists())

    def test_selection_does_not_publish_success_when_cleanup_fails(self):
        def fail_close():
            raise RuntimeError('stream cleanup failed')

        with tempfile.TemporaryDirectory() as tmp:
            iterator = TrackedIterator(paired_rows(), fail_close)
            with patch.object(comparisons, 'load_public_stream', return_value=iterator):
                with self.assertRaisesRegex(RuntimeError, 'stream cleanup failed'):
                    comparisons.data(tmp, 1, 1, max_rows=20)
            self.assertEqual(iterator.close_count, 1)
            self.assertFalse((Path(tmp) / 'data/comparisons.jsonl').exists())
            self.assertFalse((Path(tmp) / 'data/selection.json').exists())


class PublicPreflightLifecycleTests(unittest.TestCase):
    def test_preflight_publishes_after_cleanup_and_cached_resume_never_opens_stream(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / 'report.json'
            iterator = TrackedIterator(paired_rows(), lambda: self.assertFalse(output.exists()))
            with patch.object(preflight, 'metadata_stream', return_value=iterator):
                report = preflight.run(output, train_pairs=1, eval_pairs=1, max_rows=20)
            self.assertEqual(report['status'], 'candidate_sufficient')
            self.assertEqual(iterator.close_count, 1)
            self.assertEqual(iterator.next_count, 2)
            saved = output.read_bytes()
            with patch.object(preflight, 'metadata_stream') as loader:
                self.assertEqual(preflight.run(output, train_pairs=1, eval_pairs=1, max_rows=20), report)
                loader.assert_not_called()
            self.assertEqual(output.read_bytes(), saved)

    def test_preflight_closes_at_cap_and_saves_only_insufficient_report(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / 'report.json'
            iterator = TrackedIterator(paired_rows())
            with patch.object(preflight, 'metadata_stream', return_value=iterator):
                report = preflight.run(output, train_pairs=1, eval_pairs=1, max_rows=1)
            self.assertEqual(report['status'], 'insufficient_candidates')
            self.assertEqual(iterator.close_count, 1)
            self.assertEqual(iterator.next_count, 1)
            self.assertEqual(json.loads(output.read_text())['stop_reason'], 'max_rows_reached')

    def test_preflight_closes_on_iteration_failure_and_does_not_publish(self):
        for mode in ('schema', 'stream'):
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as tmp:
                def failing_rows():
                    yield paired_rows()[0]
                    raise OSError('remote read failed')

                iterator = TrackedIterator([{}] if mode == 'schema' else failing_rows())
                output = Path(tmp) / 'report.json'
                with patch.object(preflight, 'metadata_stream', return_value=iterator):
                    with self.assertRaises(ValueError if mode == 'schema' else OSError):
                        preflight.run(output, train_pairs=1, eval_pairs=1, max_rows=20)
                self.assertEqual(iterator.close_count, 1)
                self.assertFalse(output.exists())
                self.assertEqual(list(Path(tmp).glob('*.tmp')), [])

    def test_preflight_does_not_publish_success_when_cleanup_fails(self):
        def fail_close():
            raise RuntimeError('stream cleanup failed')

        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / 'report.json'
            iterator = TrackedIterator(paired_rows(), fail_close)
            with patch.object(preflight, 'metadata_stream', return_value=iterator):
                with self.assertRaisesRegex(RuntimeError, 'stream cleanup failed'):
                    preflight.run(output, train_pairs=1, eval_pairs=1, max_rows=20)
            self.assertEqual(iterator.close_count, 1)
            self.assertFalse(output.exists())


if __name__ == '__main__':
    unittest.main()
