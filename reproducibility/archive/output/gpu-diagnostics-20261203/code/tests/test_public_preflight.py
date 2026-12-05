import ast
import contextlib
import hashlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from distillation import public_preflight as preflight


def example(prompt, **changes):
    row = dict(caption=prompt, has_label=True, label_0=1., label_1=0.,
               model_0='stable-diffusion-xl-beta-a', model_1='stable-diffusion-xl-beta-b',
               image_0_uid=f'{prompt}:0', image_1_uid=f'{prompt}:1')
    row.update(changes)
    return row


def prompts_by_split(count=4, **settings):
    request = preflight.request_settings(**settings)
    result = {'train': [], 'heldout': []}
    i = 0
    while min(map(len, result.values())) < count:
        prompt = f'Prompt {i}'
        key = preflight.normalized(prompt)
        result[preflight.prompt_split(key, request)].append(prompt)
        i += 1
    return result


class PublicPreflightTests(unittest.TestCase):
    def test_source_pins_and_projected_columns_match_existing_loader(self):
        # Read constants without importing torch or creating a dataset stream.
        source = Path(preflight.__file__).with_name('comparisons.py')
        assignments = {node.targets[0].id: ast.literal_eval(node.value)
                       for node in ast.parse(source.read_text()).body
                       if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name)
                       and node.targets[0].id in ('DATASET', 'REVISION', 'COLUMNS')}
        self.assertEqual(preflight.DATASET, assignments['DATASET'])
        self.assertEqual(preflight.REVISION, assignments['REVISION'])
        self.assertEqual(list(preflight.METADATA_COLUMNS),
                         [name for name in assignments['COLUMNS'] if not name.startswith('jpg_')])
        request = preflight.request_settings()
        with patch.object(preflight, 'load_public_stream') as loader:
            self.assertIs(preflight.metadata_stream(request), loader.return_value)
        loader.assert_called_once_with(preflight.DATASET, revision=preflight.REVISION,
            split='train', columns=list(preflight.METADATA_COLUMNS), seed=329, buffer_size=32)

    def test_filters_normalization_split_and_early_stop(self):
        settings = dict(train_pairs=2, eval_pairs=2, max_rows=100)
        prompts = prompts_by_split(**settings)
        train, heldout = prompts['train'], prompts['heldout']
        rows = [example('bad label', label_0=.5, label_1=.5),
                example('missing label', has_label=False),
                example('wrong model', model_0='stable-diffusion-v1-5'),
                example('same image', image_0_uid='same', image_1_uid='same'),
                example('empty uid', image_1_uid=''), example('   '),
                example(train[0]), example('  ' + train[0].upper() + '  '),
                example(heldout[0]), example(train[1]), example(train[2]), example(heldout[1])]

        def stream():
            yield from rows
            raise AssertionError('Must stop without reading another row once both quotas are reached')

        report = preflight.count_candidates(stream(), **settings)
        self.assertEqual(report['schema_version'], 1)
        self.assertEqual(report['candidate_counts'], {'train': 2, 'heldout': 2})
        self.assertEqual(report['scanned_rows'], len(rows))
        self.assertEqual(report['status'], 'candidate_sufficient')
        self.assertEqual(report['rejected_rows']['duplicate_normalized_prompt'], 1)
        self.assertEqual(report['rejected_rows']['split_quota_already_filled'], 1)
        self.assertEqual(preflight.normalized('  Ａ\tPrompt  '), 'a prompt')
        request = preflight.request_settings(**settings)
        for prompt in train[:2] + heldout[:2]:
            fraction = int.from_bytes(hashlib.sha256(f'329:{prompt.casefold()}'.encode()).digest()[:8], 'big') / 2**64
            self.assertEqual(preflight.prompt_split(prompt.casefold(), request),
                             'heldout' if fraction < .5 else 'train')

    def test_metadata_candidates_are_explicit_upper_bound_not_image_validation(self):
        settings = dict(train_pairs=1, eval_pairs=1)
        prompts = prompts_by_split(**settings)
        shared_ids = dict(image_0_uid='shared-0', image_1_uid='shared-1')
        report = preflight.count_candidates([example(prompts[s][0], **shared_ids)
                                            for s in ('train', 'heldout')], **settings)
        self.assertEqual(report['status'], 'candidate_sufficient')
        self.assertFalse(report['image_validation_performed'])
        self.assertFalse(report['image_payload_columns_requested'])
        self.assertIn('upper-bound', report['caveat'])
        self.assertIn('shared across prompts', report['caveat'])
        self.assertIn('duplicate decoded pixels', report['caveat'])

    def test_exhaustion_and_exact_scan_cap_without_fetching_extra_row(self):
        settings = dict(train_pairs=2, eval_pairs=2)
        report = preflight.count_candidates([], **settings)
        self.assertEqual(report['status'], 'insufficient_candidates')
        self.assertEqual(report['stop_reason'], 'stream_exhausted')

        def stream():
            yield example('invalid', has_label=False)
            raise AssertionError('Scan cap must not request another row')

        report = preflight.count_candidates(stream(), max_rows=1, **settings)
        self.assertEqual(report['scanned_rows'], 1)
        self.assertEqual(report['stop_reason'], 'max_rows_reached')

    def test_schema_and_invalid_request_fail_before_iteration(self):
        with self.assertRaisesRegex(ValueError, 'schema'):
            preflight.count_candidates([{'caption': 'missing columns'}])
        for kwargs in ({'train_pairs': 0}, {'eval_pairs': True}, {'max_rows': -1},
                       {'seed': -1}, {'seed': True}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                preflight.count_candidates([], **kwargs)

    def test_cli_persists_success_and_reuses_only_identical_report(self):
        settings = dict(train_pairs=1, eval_pairs=1, max_rows=20)
        prompts = prompts_by_split(**settings)
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / 'nested/report.json'
            args = ['--output', str(output), '--train-pairs', '1', '--eval-pairs', '1', '--max-rows', '20']
            with patch.object(preflight, 'metadata_stream', return_value=iter([
                    example(prompts[s][0]) for s in ('train', 'heldout')])) as loader, \
                    contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(preflight.main(args), 0)
                saved = output.read_bytes()
                self.assertEqual(preflight.main(args), 0)
                self.assertEqual(output.read_bytes(), saved)
                loader.assert_called_once()
            report = json.loads(saved)
            self.assertEqual(report['request']['dataset_revision'], preflight.REVISION)
            with patch.object(preflight, 'metadata_stream') as loader:
                with self.assertRaisesRegex(ValueError, 'different settings'):
                    preflight.run(output, **dict(settings, seed=123))
                loader.assert_not_called()
            report['candidate_counts']['train'] = 0
            output.write_text(json.dumps(report))
            with self.assertRaisesRegex(ValueError, 'inconsistent'):
                preflight.run(output, **settings)
            self.assertEqual(list(output.parent.glob('*.tmp')), [])

    def test_cli_insufficient_counts_are_saved_and_exit_nonzero(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / 'report.json'
            with patch.object(preflight, 'metadata_stream', return_value=iter([])), \
                    contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(preflight.main(['--output', str(output)]), 2)
            report = json.loads(output.read_text())
            self.assertEqual(report['status'], 'insufficient_candidates')
            self.assertEqual(report['scanned_rows'], 0)


if __name__ == '__main__':
    unittest.main()
