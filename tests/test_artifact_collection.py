import argparse
import contextlib
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from cluster import collect_training_artifacts as collector


class ArtifactCollectionTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name).resolve()
        self.output = self.root / 'remote-output'
        self.run = self.output / 'generated-pilot'
        self.run.mkdir(parents=True)
        (self.run / 'train.jsonl').write_text('record\n')
        (self.run / 'preview').mkdir()
        (self.run / 'preview/image with spaces.png').write_bytes(b'image')
        for step in ('000025', '000100', '001000'):
            cp = self.run / ('checkpoint-' + step)
            cp.mkdir()
            (cp / 'training-state.pt').write_bytes(step.encode())

    def test_final_and_all_selection_and_safe_pointer(self):
        names = ['checkpoint-000025', 'checkpoint-001000', 'checkpoint-000100', 'checkpoint-invalid']
        selected, warnings = collector.select_checkpoints(names, None, str(self.run), 'final')
        self.assertEqual(selected, ['checkpoint-001000'])
        selected, warnings = collector.select_checkpoints(names, str(self.run / 'checkpoint-000100'), str(self.run), 'final')
        self.assertEqual(selected, ['checkpoint-000100'])
        selected, warnings = collector.select_checkpoints(names, '../other/checkpoint-000025', str(self.run), 'final')
        self.assertEqual(selected, ['checkpoint-001000'])
        self.assertTrue(warnings)
        self.assertEqual(len(collector.select_checkpoints(names, None, str(self.run), 'all')[0]), 3)

    def test_remote_inventory_is_read_only_and_does_not_follow_symlinks(self):
        outside = self.root / 'outside'
        outside.mkdir()
        (outside / 'secret').write_text('must not collect')
        (self.run / 'unsafe-link').symlink_to(outside, target_is_directory=True)
        before = sorted(str(p) for p in self.root.rglob('*'))
        inventory = collector.remote_inventory(str(self.output), str(self.root / 'missing-logs'), [], 'final')
        paths = [entry['path'] for entry in inventory['entries']]
        self.assertIn('generated-pilot/checkpoint-001000/training-state.pt', paths)
        self.assertNotIn('generated-pilot/checkpoint-000025/training-state.pt', paths)
        self.assertFalse(any('secret' in path for path in paths))
        link = next(e for e in inventory['entries'] if e['kind'] == 'symlink')
        self.assertEqual(link['target'], str(outside))
        self.assertFalse(link['copied'])
        self.assertIn('summary.json', inventory['runs'][0]['missing_artifacts'])
        self.assertEqual(before, sorted(str(p) for p in self.root.rglob('*')))

    def test_remote_program_runs_with_only_standard_library(self):
        args = dict(output_root=str(self.output), logs_root=None, requested_runs=[], mode='all')
        result = subprocess.run([sys.executable, '-S', '-c', collector.remote_program(), json.dumps(args)],
                                check=True, capture_output=True, text=True)
        inventory = json.loads(result.stdout)
        self.assertEqual(len(inventory['runs'][0]['selected_checkpoints']), 3)

    def test_path_traversal_and_local_symlink_rejected(self):
        for path in ('../escape', '/absolute', 'a/../../b', 'a\nb', 'a//b', 'a\\b'):
            with self.subTest(path=path), self.assertRaises(ValueError):
                collector.validate_relative(path)
        for name in ('../generated-pilot', 'generated-pilot/other', 'other', 'generated-..'):
            with self.subTest(name=name), self.assertRaises(ValueError):
                collector.validate_run_name(name)
        (self.root / 'local').mkdir()
        (self.root / 'local/generated-pilot').symlink_to(self.run, target_is_directory=True)
        with self.assertRaisesRegex(ValueError, 'symlink'):
            collector.ensure_local_path(self.root / 'local', 'generated-pilot/train.jsonl')

    def test_disk_requirement_conservatively_counts_all_files(self):
        entries = [dict(kind='file', bytes=100), dict(kind='file', bytes=200), dict(kind='symlink')]
        required = collector.disk_requirement(entries)
        self.assertGreater(required, 500)
        with self.assertRaisesRegex(OSError, 'Insufficient'):
            collector.require_space(entries, required - 1)
        self.assertEqual(collector.require_space(entries, required), required)

    def test_cli_requires_connection_settings_without_private_environment(self):
        with patch.dict(os.environ, {'PICK_REMOTE': '', 'PICK_REMOTE_ROOT': ''}), \
                patch.object(sys, 'argv', ['collect_training_artifacts.py']), \
                patch.object(collector, 'collect') as collect, \
                contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as error:
            collector.main()
        self.assertEqual(error.exception.code, 2)
        collect.assert_not_called()

    def test_cli_uses_environment_and_allows_explicit_override(self):
        settings = {'PICK_REMOTE': 'user@example.invalid', 'PICK_REMOTE_ROOT': '/shared/project/output'}
        with patch.dict(os.environ, settings), patch.object(sys, 'argv', ['collect_training_artifacts.py']), \
                patch.object(collector, 'collect', return_value=0) as collect:
            self.assertEqual(collector.main(), 0)
        self.assertEqual(collect.call_args.args[0].remote, settings['PICK_REMOTE'])
        self.assertEqual(collect.call_args.args[0].remote_root, settings['PICK_REMOTE_ROOT'])
        arguments = ['collect_training_artifacts.py', '--remote', 'other@example.invalid',
                     '--remote-root', '/shared/other/output', '--inventory-only']
        with patch.dict(os.environ, settings), patch.object(sys, 'argv', arguments), \
                patch.object(collector, 'collect', return_value=0) as collect:
            self.assertEqual(collector.main(), 0)
        self.assertEqual(collect.call_args.args[0].remote, 'other@example.invalid')
        self.assertEqual(collect.call_args.args[0].remote_root, '/shared/other/output')
        self.assertTrue(collect.call_args.args[0].inventory_only)

    def test_inventory_only_saves_metadata_without_rsync(self):
        local = self.root / 'local'
        args = argparse.Namespace(remote='user@example.invalid', remote_root=str(self.output),
                                  remote_logs=str(self.root / 'logs'), local_output=local,
                                  run=['generated-pilot'], checkpoint_mode='final', inventory_only=True)
        inventory = collector.remote_inventory(str(self.output), args.remote_logs, args.run, 'final')
        with patch.object(collector.subprocess, 'run', return_value=subprocess.CompletedProcess([], 0, json.dumps(inventory))) as run, \
                contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(collector.collect(args), 1)  # Requested reports are missing.
        self.assertEqual(run.call_count, 1)
        self.assertEqual(run.call_args.args[0][0], 'ssh')
        files = list((local / '.collection').glob('*/inventory.json'))
        self.assertEqual(len(files), 1)
        self.assertEqual(json.loads(files[0].read_text())['status'], 'inventory_only')
        self.assertFalse((local / 'generated-pilot').exists())

    @unittest.skipUnless(shutil.which('rsync'), 'rsync is required for the local transfer test')
    def test_real_rsync_through_mock_ssh_preserves_nested_and_spaced_files(self):
        # The SSH shim executes commands locally; no network/authentication or
        # external directories are used. The actual installed rsync is exercised.
        binary = self.root / 'bin'
        binary.mkdir()
        ssh = binary / 'ssh'
        ssh.write_text('#!/bin/sh\nif [ "$1" = "-l" ]; then shift 2; fi\nshift\nexec /bin/sh -c "$*"\n')
        ssh.chmod(0o755)
        logs = self.root / 'logs'
        logs.mkdir()
        (logs / 'pickscore-test.out').write_text('cluster log\n')
        (logs / 'unrelated.out').write_text('not selected')
        data = self.run / 'data/nested'
        data.mkdir(parents=True)
        pointer = '{"image": "/external/original image.png"}\n'
        (data / 'manifest with spaces.jsonl').write_text(pointer)
        local = self.root / 'local output with spaces'
        local.mkdir()
        (local / 'existing.txt').write_text('retain me')
        args = argparse.Namespace(remote='user@example.invalid', remote_root=str(self.output),
                                  remote_logs=str(logs), local_output=local,
                                  run=['generated-pilot'], checkpoint_mode='final', inventory_only=False)
        with patch.dict(os.environ, {'PATH': str(binary) + os.pathsep + os.environ['PATH']}), \
                contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(collector.collect(args), 1)  # Synthetic source lacks requested reports.
        self.assertEqual((local / 'generated-pilot/preview/image with spaces.png').read_bytes(), b'image')
        self.assertEqual((local / 'generated-pilot/data/nested/manifest with spaces.jsonl').read_text(), pointer)
        self.assertEqual((local / 'generated-pilot/checkpoint-001000/training-state.pt').read_bytes(), b'001000')
        self.assertFalse((local / 'generated-pilot/checkpoint-000025').exists())
        self.assertEqual((local / 'cluster-logs/pickscore-test.out').read_text(), 'cluster log\n')
        self.assertFalse((local / 'cluster-logs/unrelated.out').exists())
        self.assertEqual((local / 'existing.txt').read_text(), 'retain me')
        inventory = json.loads(next((local / '.collection').glob('*/inventory.json')).read_text())
        self.assertEqual(inventory['status'], 'partial')
        self.assertEqual(inventory['local_verification_failures'], [])
        self.assertIn('not downloaded', inventory['external_references'])


if __name__ == '__main__':
    unittest.main()
