import json
import gzip
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
import tempfile
import unittest
from unittest import mock

from scripts import public_training_handoff as handoff


class HandoffTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.repo = Path(self.temp.name).resolve() / 'repo'
        self.run = self.repo / 'output/public1k64-example'
        self.run.mkdir(parents=True)
        self.snapshot = self.repo / 'output/private-handoff/capture-new'
        self.public = self.repo / 'results/handoff-new'
        (self.run / 'status.json').write_text('{"status":"running"}\n')

    def capture(self, **kwargs):
        return handoff.capture(self.repo, ['public1k64-example'], [], self.snapshot, **kwargs)

    def test_capture_keeps_reports_and_checkpoint_metadata_not_weights_or_images(self):
        checkpoint = self.run / 'checkpoint-000010'
        checkpoint.mkdir()
        (checkpoint / 'config.json').write_text('{"updates":250,"step":10}')
        (checkpoint / 'checkpoint-integrity.json').write_text('{"step":10,"sha256":{"training-state.pt":"abc"}}')
        (checkpoint / 'training-state.pt').write_bytes(b'private model')
        (checkpoint / 'pytorch_lora_weights.safetensors').write_bytes(b'weights')
        (self.run / 'geometry.pt').write_bytes(b'geometry')
        (self.run / 'preview').mkdir()
        (self.run / 'preview/a.png').write_bytes(b'image')
        (self.run / 'train.jsonl').write_text('{"step":1,"loss":0.25}\n')
        with mock.patch.object(handoff, 'snapshot_file', wraps=handoff.snapshot_file) as reader:
            report = self.capture(make_tar=True)
        copied = [item['path'] for item in report['files']]
        self.assertIn('output/public1k64-example/checkpoint-000010/config.json', copied)
        self.assertFalse(any(Path(name).suffix in handoff.WEIGHTS for name in copied))
        self.assertTrue(all(call.args[0].suffix not in handoff.WEIGHTS for call in reader.call_args_list))
        self.assertTrue(any(item.get('bytes') == len(b'private model') for item in report['omitted']))
        with tarfile.open(self.snapshot.with_name('capture-new.tar.gz')) as archive:
            self.assertTrue(all(not member.issym() and not member.islnk() for member in archive))
            self.assertTrue(all(not name.endswith(('.pt', '.safetensors', '.png')) for name in archive.getnames()))

    def test_partial_jsonl_truncates_only_final_unterminated_record(self):
        data = b'{"step":1,"loss":0.5}\n{"step":2'
        (self.run / 'train.jsonl').write_bytes(data)
        report = self.capture()
        entry = next(item for item in report['files'] if item['path'].endswith('train.jsonl'))
        self.assertEqual(entry['jsonl_records'], 1)
        self.assertEqual(entry['incomplete_final_record_bytes_omitted'], len(b'{"step":2'))
        self.assertTrue(entry['snapshot_is_prefix'])
        self.assertNotIn('original_sha256', entry)
        self.assertEqual((self.snapshot / entry['path']).read_bytes(), data.splitlines(keepends=True)[0])
        self.assertEqual(report['collection_status'], 'partial')
        self.assertEqual((self.run / 'train.jsonl').read_bytes(), data)

    def test_malformed_middle_or_terminated_final_record_is_not_silently_fixed(self):
        for data in (b'{bad}\n{"step":1}\n', b'{"step":1}\n{bad}\n'):
            with self.assertRaises(ValueError):
                handoff.jsonl_prefix(data)
        self.assertEqual(handoff.jsonl_prefix(b'{"step":1}'), (b'{"step":1}', 1, 0))

    def test_source_changed_during_capture_is_flagged(self):
        (self.run / 'train.jsonl').write_text('{"step":1}\n')
        original = os.fstat
        calls = []
        def fstat(fd):
            result = original(fd)
            calls.append(result)
            if len(calls) == 2:
                values = list(result)
                values[6] += 20  # st_size; simulate append after the read.
                return os.stat_result(values)
            return result
        with mock.patch.object(os, 'fstat', side_effect=fstat):
            record = handoff.snapshot_file(self.run / 'train.jsonl', self.snapshot / 'train.jsonl', 1000)
        self.assertTrue(record['source_changed_during_read'])
        self.assertTrue(record['snapshot_is_prefix'])
        self.assertNotIn('original_sha256', record)

    def test_symlinks_are_not_followed_and_unsafe_explicit_paths_fail(self):
        external = self.repo / 'external.json'
        external.write_text('{"step":999}')
        (self.run / 'report.json').symlink_to(external)
        (self.run / 'diagnostics').symlink_to(external.parent, target_is_directory=True)
        report = self.capture()
        self.assertEqual(len(report['files']), 1)
        self.assertEqual(sum(item['reason'] == 'symlink not followed' for item in report['omitted']), 2)
        for name in ('../external', '/external', 'a//b', 'a\\b', 'a\nb'):
            with self.assertRaises(ValueError):
                handoff.relative_name(name)

    def test_source_symlink_root_is_rejected_before_creating_snapshot(self):
        (self.repo / 'output/symlink').symlink_to(self.run, target_is_directory=True)
        with self.assertRaises(ValueError):
            handoff.capture(self.repo, ['symlink'], [], self.snapshot)
        self.assertFalse(self.snapshot.exists())

    def test_size_limits_prevent_reading_oversized_file(self):
        (self.run / 'report.json').write_text('{"payload":"' + 'a'*100 + '"}')
        with mock.patch.object(handoff, 'snapshot_file', wraps=handoff.snapshot_file) as reader:
            report = self.capture(max_file_bytes=50, max_total_bytes=50)
        self.assertLessEqual(report['total_snapshot_bytes'], 50)
        self.assertFalse(any(call.args[0].name == 'report.json' for call in reader.call_args_list))
        self.assertTrue(any(item['reason'] == 'per-file or total capture limit' for item in report['omitted']))

    def test_credentials_are_excluded_from_snapshot_and_explicit_logs(self):
        (self.run / 'environment.json').write_text('{"api_key":"private-value","loss":1.0}')
        (self.run / '.netrc').write_text('password abc')
        logs = self.repo / 'logs'
        logs.mkdir()
        (logs / 'experiment.out').write_text('WANDB_API_KEY=secret-value\n')
        report = handoff.capture(self.repo, ['public1k64-example'], ['experiment.out'], self.snapshot)
        self.assertEqual(len(report['files']), 1)
        self.assertEqual(len(report['errors']), 2)
        self.assertFalse((self.snapshot / 'logs/experiment.out').exists())

    def test_missing_reports_and_running_status_remain_explicit(self):
        report = handoff.capture(self.repo, ['public1k64-example', 'missing-run'], [], self.snapshot)
        self.assertEqual(report['collection_status'], 'partial')
        self.assertEqual(report['run_statuses']['public1k64-example'], 'running')
        self.assertEqual(report['run_statuses']['missing-run'], 'unavailable')

    def test_package_redacts_identity_and_keeps_metric_numbers(self):
        payload = dict(step=10, loss=0.12345, prompt_id=18800001, seed=18800001, uid=1234, gid='image-group-a',
            account='private-account', geometry_job_id=18800001,
            source='/storage/share/data/private-user/project/checkpoint-000010',
            home='/sailhome/private-user/.cache', hostname='private-node-5',
            details='private-user@login.example.edu --account=private-account afterok:18800001',
            submitted_jobs=[dict(id='18800001', label='Benchmark')])
        (self.run / 'report.json').write_text(json.dumps(payload))
        logs = self.repo / 'logs'
        logs.mkdir()
        (logs / 'benchmark-18800001.out').write_text('Benchmark: 18800001\nloss=0.12345\n')
        handoff.capture(self.repo, ['public1k64-example'], ['benchmark-18800001.out'], self.snapshot)
        before = (self.snapshot / 'output/public1k64-example/report.json').read_bytes()
        result = handoff.package(self.snapshot, self.public, repo=self.repo, redact_literals=['private-user'])
        published = json.loads((self.public / 'public1k64-example/report.json').read_text())
        for field in ('step', 'loss', 'prompt_id', 'seed', 'uid', 'gid'):
            self.assertEqual(published[field], payload[field])
        self.assertEqual(published['geometry_job_id'], 'PRIVATE_ID')
        self.assertEqual(published['submitted_jobs'][0]['id'], 'PRIVATE_ID')
        texts = '\n'.join(path.read_text() for path in self.public.rglob('*') if path.is_file())
        for private in ('private-user', 'private-account', 'private-node-5', 'login.example.edu', '/sailhome/'):
            self.assertNotIn(private, texts)
        self.assertIn('scheduler-logs/log-001.out', [entry['path'] for entry in result['files']])
        self.assertEqual(before, (self.snapshot / 'output/public1k64-example/report.json').read_bytes())
        for entry in result['files']:
            self.assertEqual(handoff.digest((self.public / entry['path']).read_bytes()), entry['public_sha256'])

    def test_tampered_snapshot_fails_hash_verification(self):
        self.capture()
        (self.snapshot / 'output/public1k64-example/status.json').write_text('{}')
        with self.assertRaisesRegex(ValueError, 'hash/size mismatch'):
            handoff.package(self.snapshot, self.public)

    def test_no_existing_capture_or_public_bundle_is_overwritten(self):
        self.capture()
        with self.assertRaises(FileExistsError):
            self.capture()
        handoff.package(self.snapshot, self.public)
        with self.assertRaises(FileExistsError):
            handoff.package(self.snapshot, self.public)

    def test_timing_and_optional_charts_are_allowlisted_without_previews(self):
        timing = self.repo / 'output/experiment-timings'
        timing.mkdir()
        (timing / 'some-generated-filename.json').write_text('{"wall_seconds":33.0}')
        (self.run / 'metrics.png').write_bytes(b'chart')
        report = handoff.capture(self.repo, ['public1k64-example', 'experiment-timings'], [], self.snapshot, figures=True)
        self.assertTrue(any(item['path'].endswith('metrics.png') for item in report['files']))
        self.assertTrue(any(item['path'].endswith('some-generated-filename.json') for item in report['files']))
        self.assertFalse(handoff.allowed('output/run/preview/metrics.png', figures=True))
        self.assertFalse(handoff.allowed('output/run/metrics.png'))

    def test_capture_cli_is_standalone_stdlib(self):
        script = self.repo.parent / 'standalone.py'
        shutil.copyfile(handoff.__file__, script)
        process = subprocess.run([sys.executable, str(script), 'capture', '--repo', str(self.repo),
            '--run', 'public1k64-example', '--destination', str(self.snapshot)],
            cwd=self.repo.parent, capture_output=True, text=True)
        self.assertEqual(process.returncode, 0, process.stderr)
        self.assertEqual(json.loads(process.stdout)['files'], 1)

    def test_gzip_roundtrip_preserves_sanitized_jsonl_numeric_values(self):
        rows = [dict(step=i, loss=0.12345, prompt_id=i, source='/storage/share/data/private-user/file') for i in range(20)]
        (self.run / 'evaluation.jsonl').write_text(''.join(json.dumps(row)+'\n' for row in rows))
        self.capture()
        report = handoff.package(self.snapshot, self.public, gzip_over_bytes=100)
        entry = next(item for item in report['files'] if item['path'].endswith('evaluation.jsonl.gz'))
        raw = gzip.decompress((self.public / entry['path']).read_bytes())
        decoded = [json.loads(line) for line in raw.splitlines()]
        self.assertEqual([(row['step'], row['loss'], row['prompt_id']) for row in decoded],
                         [(row['step'], row['loss'], row['prompt_id']) for row in rows])
        self.assertNotIn(b'private-user', raw)
        self.assertEqual(handoff.digest(raw), entry['redacted_uncompressed_sha256'])
        self.assertEqual(len(raw), entry['redacted_uncompressed_bytes'])
        self.assertEqual(entry['compression'], 'gzip')
        self.assertTrue(entry['numeric_experiment_fields_verified'])

    def test_explicit_timing_subpath_is_supported_and_scheduler_filename_is_redacted(self):
        path = self.repo / 'output/experiment-timings/public1k64-example/training-18855821.json'
        path.parent.mkdir(parents=True)
        path.write_text('{"slurm_job_id":18855821,"wall_seconds":34.5}')
        relative = str(path.relative_to(self.repo / 'output'))
        handoff.capture(self.repo, [relative], [], self.snapshot)
        result = handoff.package(self.snapshot, self.public)
        self.assertEqual(result['files'][0]['path'], 'experiment-timings/public1k64-example/timing-001.json')
        for file in self.public.rglob('*'):
            if file.is_file():
                self.assertNotIn('18855821', file.read_text())
        self.assertEqual(json.loads((self.public / result['files'][0]['path']).read_text())['wall_seconds'], 34.5)

    def test_unrelated_parent_provenance_is_not_traversed(self):
        parent = self.run / 'parent-provenance'
        parent.mkdir()
        (parent / 'report.json').write_text('{"old_train_prompts":5000}')
        result = self.capture()
        self.assertFalse(any('parent-provenance' in entry['path'] for entry in result['files']))

    def test_path_dictionary_keys_are_redacted_without_changing_numeric_values(self):
        payload = dict(source_sha256={
            '/storage/share/data/private-user/project/geometry.pt': 'abc123',
            '/storage/share/data/private-user/project/checkpoint-000010/config.json': 'def456'},
            counts={'/storage/share/data/private-user/project/data': dict(images=64, energy=.75)},
            prompt_id=123, seed=456)
        (self.run / 'evaluation-contract.json').write_text(json.dumps(payload))
        self.capture()
        result = handoff.package(self.snapshot, self.public)
        public_path = self.public / 'public1k64-example/evaluation-contract.json'
        rendered = public_path.read_text()
        self.assertNotIn('/storage/share/data', rendered)
        self.assertNotIn('private-user', rendered)
        report = json.loads(rendered)
        self.assertEqual(report['source_sha256'], {
            '/CLUSTER_STORAGE/project/geometry.pt': 'abc123',
            '/CLUSTER_STORAGE/project/checkpoint-000010/config.json': 'def456'})
        self.assertEqual(report['counts']['/CLUSTER_STORAGE/project/data'], dict(images=64, energy=.75))
        self.assertEqual((report['prompt_id'], report['seed']), (123,456))
        entry = next(row for row in result['files'] if row['path'].endswith('evaluation-contract.json'))
        self.assertTrue(entry['numeric_experiment_fields_verified'])

    def test_colliding_redacted_dictionary_keys_fail_without_merging_evidence(self):
        (self.run / 'report.json').write_text(json.dumps(dict(counts={
            '/storage/share/data/user-one/project/data': 64,
            '/storage/share/data/user-two/project/data': 128})))
        self.capture()
        with self.assertRaisesRegex(ValueError, 'key collision'):
            handoff.package(self.snapshot, self.public)
        self.assertFalse((self.public / 'public1k64-example/report.json').exists())


if __name__ == '__main__':
    unittest.main()
