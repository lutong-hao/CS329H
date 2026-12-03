import argparse
import io
import json
import os
from pathlib import Path
import shlex
import subprocess
import tarfile
import tempfile
import unittest
from unittest import mock

from cluster import continue_public2k as controller


class ContinuationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name).resolve() / 'repo with spaces'
        self.root.mkdir()
        (self.root / 'cluster').mkdir()
        (self.root / 'cluster/continue_public2k.py').write_text('controller fixture')
        (self.root / 'output').mkdir()
        self.archive = self.root / 'output/public2k64-tools.tar.gz'
        self.make_archive()
        self.args = argparse.Namespace(stage='queue', repo=self.root, archive=self.archive,
            archive_sha256=controller.sha(self.archive), old_job_id=111, watcher_job_id=222,
            receipt_root=self.root / 'output/continuation', account='test-group', partition='test',
            gpu_type='h200nvl', train_prompts=2000, benchmark_updates=20)

    def make_archive(self, extra=None):
        with tarfile.open(self.archive, 'w:gz') as archive:
            for name in sorted(controller.ARCHIVE_FILES):
                data = ('new:' + name).encode()
                member = tarfile.TarInfo(name)
                member.size = len(data)
                member.mode = 0o644
                archive.addfile(member, io.BytesIO(data))
            if extra is not None:
                archive.addfile(extra)

    def result(self, text='', code=0, stderr=''):
        return subprocess.CompletedProcess([], code, text, stderr)

    def queue(self):
        calls = []
        def submit(args, stage, dependency, record, save):
            calls.append((stage, dependency))
            record['submitted_jobs'].append(dict(label=stage + ' coordinator', id='333'))
            save()
        with mock.patch.object(controller, 'active_jobs', return_value=[]), \
                mock.patch.object(controller, 'submit_stage', side_effect=submit):
            report = controller.run_stage(self.args)
        return report, calls

    def test_queue_is_once_only_and_uses_cancel_compatible_dependency(self):
        record, calls = self.queue()
        self.assertEqual(calls, [('prepare', 'afterany:111,afterok:222')])
        self.assertEqual(record['status'], 'complete')
        self.assertEqual(len(record['target_snapshot']), 23)
        self.assertFalse((self.root / 'cluster/public5k64_env.sh').exists())
        with self.assertRaises(FileExistsError):
            self.queue()

    def test_failed_attempt_stays_failed_and_cannot_repeat(self):
        with mock.patch.object(controller, 'active_jobs', side_effect=RuntimeError('scheduler down')):
            with self.assertRaises(RuntimeError):
                controller.run_stage(self.args)
        report = json.loads((self.args.receipt_root / 'queue.status.json').read_text())
        self.assertEqual(report['status'], 'failed')
        self.assertIn('scheduler down', report['error'])
        with self.assertRaises(FileExistsError):
            self.queue()

    def test_archive_wrong_hash_and_links_are_rejected(self):
        with self.assertRaises(ValueError):
            controller.read_archive(self.archive, '0' * 64)
        member = tarfile.TarInfo('cluster/escape')
        member.type = tarfile.SYMTYPE
        member.linkname = '/tmp'
        self.make_archive(member)
        with self.assertRaises(ValueError):
            controller.read_archive(self.archive, controller.sha(self.archive))

    def test_symlink_target_and_parent_are_rejected(self):
        target = self.root / 'cluster/public5k64_env.sh'
        target.symlink_to(self.root / 'does-not-exist')
        with self.assertRaises(ValueError):
            controller.snapshot_targets(self.root, controller.ARCHIVE_FILES)
        target.unlink()
        (self.root / 'docs').symlink_to(self.root / 'output', target_is_directory=True)
        with self.assertRaises(ValueError):
            controller.snapshot_targets(self.root, controller.ARCHIVE_FILES)

    def test_install_checks_all_snapshot_targets_before_writing(self):
        self.args.receipt_root.mkdir()
        snapshot = controller.snapshot_targets(self.root, controller.ARCHIVE_FILES)
        changed = self.root / 'cluster/public5k64_env.sh'
        changed.write_text('changed concurrently')
        with self.assertRaises(ValueError):
            controller.install_archive(self.args, snapshot, {}, lambda: None)
        self.assertEqual(changed.read_text(), 'changed concurrently')
        self.assertFalse((self.root / 'cluster/public2k64_reduce.sh').exists())

    def test_install_retains_backup_and_installed_hashes(self):
        old = self.root / 'cluster/public5k64_env.sh'
        old.write_text('old settings')
        snapshot = controller.snapshot_targets(self.root, controller.ARCHIVE_FILES)
        record = {}
        controller.install_archive(self.args, snapshot, record, lambda: None)
        self.assertEqual((self.args.receipt_root / 'backup/cluster/public5k64_env.sh').read_text(), 'old settings')
        self.assertEqual(old.read_text(), 'new:cluster/public5k64_env.sh')
        self.assertEqual(len(record['installed_files']), 23)
        self.assertEqual(record['installed_sha256'], controller.snapshot_targets(self.root, controller.ARCHIVE_FILES))

    def test_duplicate_jobs_or_output_refused_but_own_job_allowed(self):
        for name in ('public1k64-geometry', 'public2k64-geometry', 'public5k64-pres1e-2-benchmark', 'subset-import'):
            job = dict(id='300', name=name, state='RUNNING')
            with self.assertRaises(ValueError):
                controller.check_duplicates(self.root, [job])
            controller.check_duplicates(self.root, [job], own_job='300')
        (self.root / 'output' / controller.input_name(2000)).mkdir()
        with self.assertRaises(ValueError):
            controller.check_duplicates(self.root, [])
        controller.check_duplicates(self.root, [], allow_inputs=True)

    def test_scheduler_command_quotes_paths_and_preserves_job_identity(self):
        calls = []
        def runner(command, **kwargs):
            calls.append((command, kwargs))
            return self.result('555;cluster\n')
        record = {}
        result = controller.submit_stage(self.args, 'prepare', 'afterany:111,afterok:222',
                                         record, lambda: None, runner=runner)
        self.assertEqual(result, '555')
        command, kwargs = calls[0]
        self.assertIn('--no-requeue', command)
        self.assertIn('--dependency=afterany:111,afterok:222', command)
        self.assertIn('--kill-on-invalid-dep=yes', command)
        self.assertFalse(any('--gres' in item for item in command))
        wrapped = next(item.split('=', 1)[1] for item in command if item.startswith('--wrap='))
        self.assertEqual(shlex.split(wrapped), controller.stage_command(self.args, 'prepare'))
        self.assertNotIn('pending_submission', record)
        self.assertEqual(kwargs['env']['PICK_PUBLIC_TRAIN_PROMPTS'], '2000')
        self.assertEqual(kwargs['env']['PICK_PUBLIC_ACCUMULATION_STEPS'], '8')
        self.assertEqual(kwargs['env']['PICK_PUBLIC_UPDATES'], '250')
        self.assertEqual(kwargs['env']['PICK_BENCHMARK_UPDATES'], '20')

    def test_uncertain_submission_preserves_response_and_pending_marker(self):
        record = {}
        with self.assertRaises(ValueError):
            controller.submit_stage(self.args, 'prepare', 'afterany:111', record, lambda: None,
                                     runner=lambda *a, **kw: self.result('unexpected submission response'))
        self.assertIn('pending_submission', record)
        self.assertEqual(record['last_submission_stdout'], 'unexpected submission response')

    def test_environment_drops_old_paths_and_scheduler_gpu_override(self):
        with mock.patch.dict(os.environ, {'PICK_PUBLIC5K_INPUTS': '/old', 'PICK_PUBLIC5K_DPO': '/old-dpo',
                'PICK_DPO_BETA': '123', 'SBATCH_GRES': 'gpu:8', 'PICK_PUBLIC_IMAGES': '/old-images',
                'PICK_PUBLIC_ACCUMULATION_STEPS': '999', 'PICK_PUBLIC_UPDATES': '888',
                'PICK_BENCHMARK_UPDATES': '999'}):
            env = controller.clean_environment(self.args)
        for key in ('PICK_PUBLIC5K_INPUTS', 'PICK_PUBLIC5K_DPO', 'PICK_DPO_BETA', 'SBATCH_GRES', 'PICK_PUBLIC_IMAGES'):
            self.assertNotIn(key, env)
        self.assertEqual(env['PICK_PUBLIC5K_GPU_TYPE'], 'h200nvl')
        self.assertEqual(env['PICK_PUBLIC_ACCUMULATION_STEPS'], '8')
        self.assertEqual(env['PICK_PUBLIC_UPDATES'], '250')
        self.assertEqual(env['PICK_BENCHMARK_UPDATES'], '20')

    def test_prepare_refuses_active_writer_before_install(self):
        self.queue()
        self.args.stage = 'prepare'
        with mock.patch.object(controller, 'active_jobs', return_value=[dict(id='111', name='public5k64-geometry', state='COMPLETING')]):
            with self.assertRaises(ValueError):
                controller.run_stage(self.args)
        self.assertFalse((self.root / 'cluster/public5k64_env.sh').exists())

    def test_prepare_requires_all_first_2000_saved_caches(self):
        self.queue()
        self.args.stage = 'prepare'
        with mock.patch.object(controller, 'active_jobs', return_value=[]):
            with self.assertRaisesRegex(ValueError, 'anchor is missing'):
                controller.run_stage(self.args)
        self.assertFalse((self.root / 'cluster/public5k64_env.sh').exists())

    def test_prepare_installs_then_schedules_only_geometry_dependent_benchmark(self):
        self.queue()
        cache = self.root / 'output' / controller.OLD_INPUT_NAME / 'geometry-anchors/original-compact'
        cache.mkdir(parents=True)
        for i in range(2000):
            (cache / f'{i:06d}.pt').write_bytes(b'cached')
        self.args.stage = 'prepare'
        calls = []
        def launch(args, command, record, save):
            calls.append(command)
            record['submitted_jobs'].extend([dict(label='Subset preparation', id='444'), dict(label='Subset geometry', id='445')])
            return ''
        with mock.patch.object(controller, 'active_jobs', return_value=[]), \
                mock.patch.object(controller, 'run_logged', side_effect=launch), \
                mock.patch.object(controller, 'submit_stage') as submit:
            report = controller.run_stage(self.args)
        self.assertEqual(report['status'], 'complete')
        self.assertEqual(calls, [['bash', 'cluster/public2k64_reduce.sh']])
        self.assertEqual(submit.call_args.args[1:3], ('benchmark', 'afterok:445'))

    def prepare_benchmark_fixture(self):
        self.queue()
        installed = controller.snapshot_targets(self.root, controller.ARCHIVE_FILES)
        controller.atomic_json(self.args.receipt_root / 'prepare.status.json',
                               dict(status='complete', installed_sha256=installed))
        inputs = self.root / 'output' / controller.input_name(self.args.train_prompts)
        inputs.mkdir()
        (inputs / 'geometry.complete').write_text('complete')
        (inputs / 'status.json').write_text(json.dumps(dict(status='ready_for_training')))
        self.args.stage = 'benchmark'

    def test_benchmark_submits_timing_after_exactly_three_evaluations(self):
        self.prepare_benchmark_fixture()
        def launch(args, command, record, save):
            self.assertEqual(command, ['bash', 'cluster/public5k64_comparison.sh', 'benchmark'])
            record['submitted_jobs'].extend(dict(label=label, id=str(i)) for i, label in enumerate([
                'Benchmark', 'Checkpoint-20 evaluation', 'Benchmark', 'Checkpoint-20 evaluation',
                'DPO benchmark', 'Checkpoint-20 evaluation'], 500))
            return ''
        with mock.patch.object(controller, 'active_jobs', return_value=[]), \
                mock.patch.object(controller, 'run_logged', side_effect=launch), \
                mock.patch.object(controller, 'submit_stage') as submit:
            report = controller.run_stage(self.args)
        self.assertEqual(report['status'], 'complete')
        self.assertEqual(submit.call_args.args[1:3], ('timing', 'afterok:501:503:505'))

    def test_partial_benchmark_launch_is_not_retried(self):
        self.prepare_benchmark_fixture()
        def launch(args, command, record, save):
            record['submitted_jobs'].append(dict(label='Benchmark', id='500'))
            save()
            raise RuntimeError('second submission failed')
        with mock.patch.object(controller, 'active_jobs', return_value=[]), \
                mock.patch.object(controller, 'run_logged', side_effect=launch), \
                mock.patch.object(controller, 'submit_stage') as submit:
            with self.assertRaises(RuntimeError):
                controller.run_stage(self.args)
        submit.assert_not_called()
        report = json.loads((self.args.receipt_root / 'benchmark.status.json').read_text())
        self.assertEqual(report['submitted_jobs'][0]['id'], '500')
        with self.assertRaises(FileExistsError):
            controller.run_stage(self.args)

    def test_timing_requires_ready_flags_and_does_not_train(self):
        self.queue()
        controller.atomic_json(self.args.receipt_root / 'benchmark.status.json', dict(status='complete'))
        controller.atomic_json(self.args.receipt_root / 'prepare.status.json', dict(status='complete',
            installed_sha256=controller.snapshot_targets(self.root, controller.ARCHIVE_FILES)))
        self.args.stage = 'timing'
        report = dict(training_benchmarks_ready=True, matched_evaluation_benchmarks=True, scenarios=[])
        with mock.patch.object(controller, 'run_logged', return_value=json.dumps(report)) as launched, \
                mock.patch.object(controller, 'submit_stage') as submitted:
            result = controller.run_stage(self.args)
        self.assertEqual(launched.call_args.args[1], ['bash', 'cluster/public5k64_comparison.sh', 'timing'])
        submitted.assert_not_called()
        self.assertEqual(json.loads((self.root / 'output/public2k64-runtime.json').read_text()), report)
        self.assertEqual(result['status'], 'complete')

    def test_child_output_streaming_retains_partial_ids_and_exit_code(self):
        self.args.receipt_root.mkdir()
        record = {}
        code = "print('Benchmark: 777', flush=True); raise SystemExit(3)"
        import sys
        with self.assertRaises(RuntimeError):
            controller.run_logged(self.args, [sys.executable, '-c', code], record, lambda: None)
        self.assertEqual(record['child_exit_code'], 3)
        self.assertEqual(record['submitted_jobs'], [dict(label='Benchmark', id='777')])
        self.assertIn('777', (self.args.receipt_root / 'queue.child.log').read_text())

    def test_squeue_errors_never_mean_empty_queue(self):
        with self.assertRaises(RuntimeError):
            controller.active_jobs(runner=lambda *a, **kw: self.result(code=1, stderr='controller unavailable'))
        jobs = controller.active_jobs(runner=lambda *a, **kw: self.result('123|public5k64-geometry|RUNNING\n'))
        self.assertEqual(jobs[0]['id'], '123')

    def test_1k_profile_routes_scheduler_environment_and_output_names(self):
        self.args.train_prompts = 1000
        self.assertEqual(controller.input_name(1000), 'public1k64-inputs-256-min14-fp32')
        self.assertTrue(all(name.startswith('public1k64-') for name in controller.run_names(1000)))
        command = controller.stage_command(self.args, 'prepare')
        self.assertEqual(command[command.index('--train-prompts') + 1], '1000')
        calls = []
        def runner(command, **kwargs):
            calls.append((command, kwargs))
            return self.result('600\n')
        controller.submit_stage(self.args, 'prepare', 'afterany:111,afterok:222', {}, lambda: None,
                                runner=runner)
        command, options = calls[0]
        self.assertIn('--job-name=public1k64-cont-prepare', command)
        self.assertEqual(options['env']['PICK_PUBLIC_TRAIN_PROMPTS'], '1000')
        self.assertEqual(options['env']['PICK_PUBLIC_ACCUMULATION_STEPS'], '4')
        self.assertEqual(options['env']['PICK_PUBLIC_UPDATES'], '250')
        self.assertTrue(any('public1k64-cont-prepare-%j.out' in item for item in command))
        with self.assertRaises(ValueError):
            controller.experiment_prefix(1500)

    def test_1k_refuses_other_profile_jobs_but_not_threshold_watcher(self):
        self.args.train_prompts = 1000
        for name in ('public1k64-cont-prepare', 'public2k64-cont-prepare',
                     'public2k64-dpo-benchmark', 'public1k64-subset'):
            with self.assertRaises(ValueError):
                controller.check_duplicates(self.root, [dict(id='500', name=name, state='PENDING')],
                                            train_prompts=1000)
        controller.check_duplicates(self.root,
            [dict(id='501', name='stop-geometry-1000', state='RUNNING')], train_prompts=1000)
        inputs = self.root / 'output' / controller.input_name(1000)
        inputs.mkdir()
        with self.assertRaises(ValueError):
            controller.check_duplicates(self.root, [], train_prompts=1000)

    def test_1k_pipeline_uses_only_first_1000_caches_then_benchmark_and_timing(self):
        self.run_1k_pipeline(20)

    def test_1k_ten_update_pipeline_propagates_cap_without_full_training(self):
        self.run_1k_pipeline(10)

    def run_1k_pipeline(self, benchmark_updates):
        self.args.train_prompts = 1000
        self.args.benchmark_updates = benchmark_updates
        self.args.receipt_root = self.root / 'output/public1k64-benchmark-continuation'
        self.queue()
        cache = self.root / 'output' / controller.OLD_INPUT_NAME / 'geometry-anchors/original-compact'
        cache.mkdir(parents=True)
        for i in range(1000):
            (cache / f'{i:06d}.pt').write_bytes(b'cached')
        calls = []
        timing = dict(training_benchmarks_ready=True, matched_evaluation_benchmarks=True, scenarios=[])
        def launch(args, command, record, save):
            self.assertEqual(controller.clean_environment(args)['PICK_PUBLIC_TRAIN_PROMPTS'], '1000')
            self.assertEqual(controller.clean_environment(args)['PICK_PUBLIC_ACCUMULATION_STEPS'], '4')
            self.assertEqual(controller.clean_environment(args)['PICK_PUBLIC_UPDATES'], '250')
            self.assertEqual(controller.clean_environment(args)['PICK_BENCHMARK_UPDATES'], str(benchmark_updates))
            command_args = controller.stage_command(args, 'timing')
            self.assertEqual(command_args[command_args.index('--benchmark-updates') + 1], str(benchmark_updates))
            calls.append(command)
            if args.stage == 'prepare':
                record['submitted_jobs'].extend([
                    dict(label='Subset preparation', id='700'), dict(label='Subset geometry', id='701')])
            elif args.stage == 'benchmark':
                eval_label = f'Checkpoint-{benchmark_updates} evaluation'
                record['submitted_jobs'].extend(dict(label=label, id=str(i)) for i, label in enumerate([
                    'Benchmark', eval_label, 'Benchmark', eval_label,
                    'DPO benchmark', eval_label], 710))
            else:
                return json.dumps(timing)
            return ''
        with mock.patch.object(controller, 'active_jobs', return_value=[]), \
                mock.patch.object(controller, 'run_logged', side_effect=launch), \
                mock.patch.object(controller, 'submit_stage') as submit:
            self.args.stage = 'prepare'
            controller.run_stage(self.args)
            self.assertEqual(submit.call_args.args[1:3], ('benchmark', 'afterok:701'))
            inputs = self.root / 'output' / controller.input_name(1000)
            inputs.mkdir()
            (inputs / 'geometry.complete').write_text('complete')
            (inputs / 'status.json').write_text(json.dumps(dict(status='ready_for_training')))
            self.args.stage = 'benchmark'
            controller.run_stage(self.args)
            self.assertEqual(submit.call_args.args[1:3], ('timing', 'afterok:711:713:715'))
            self.args.stage = 'timing'
            controller.run_stage(self.args)
        self.assertEqual(calls, [['bash', 'cluster/public2k64_reduce.sh'],
            ['bash', 'cluster/public5k64_comparison.sh', 'benchmark'],
            ['bash', 'cluster/public5k64_comparison.sh', 'timing']])
        self.assertEqual(json.loads((self.root / 'output/public1k64-runtime.json').read_text()), timing)
        self.assertFalse((self.root / 'output/public2k64-runtime.json').exists())
        self.assertFalse((cache / '001000.pt').exists())

    def test_profile_change_after_queue_fails_closed(self):
        self.args.train_prompts = 1000
        self.queue()
        self.args.stage = 'prepare'
        self.args.train_prompts = 2000
        with self.assertRaisesRegex(ValueError, 'mismatched original queue'):
            controller.run_stage(self.args)

    def test_benchmark_length_change_after_queue_fails_closed(self):
        self.args.benchmark_updates = 10
        self.queue()
        self.args.stage = 'prepare'
        self.args.benchmark_updates = 20
        with self.assertRaisesRegex(ValueError, 'mismatched original queue'):
            controller.run_stage(self.args)

    def test_ten_update_coordinator_rejects_twenty_update_evaluation_labels(self):
        self.args.benchmark_updates = 10
        self.prepare_benchmark_fixture()
        def launch(args, command, record, save):
            record['submitted_jobs'].extend(dict(label=label, id=str(i)) for i, label in enumerate([
                'Benchmark', 'Checkpoint-20 evaluation', 'Benchmark', 'Checkpoint-20 evaluation',
                'DPO benchmark', 'Checkpoint-20 evaluation'], 800))
            return ''
        with mock.patch.object(controller, 'active_jobs', return_value=[]), \
                mock.patch.object(controller, 'run_logged', side_effect=launch), \
                mock.patch.object(controller, 'submit_stage') as submit:
            with self.assertRaisesRegex(ValueError, 'Checkpoint-10 evaluation'):
                controller.run_stage(self.args)
        submit.assert_not_called()

    def test_ten_update_submission_lines_are_recorded(self):
        self.args.receipt_root.mkdir()
        record = {}
        import sys
        controller.run_logged(self.args, [sys.executable, '-c', "print('Checkpoint-10 evaluation: 900')"],
                              record, lambda: None)
        self.assertEqual(record['submitted_jobs'], [dict(label='Checkpoint-10 evaluation', id='900')])


if __name__ == '__main__':
    unittest.main()
