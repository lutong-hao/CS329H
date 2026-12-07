import argparse
import json
import os
from pathlib import Path
import shlex
import subprocess
import tempfile
import unittest
from unittest import mock

from cluster import benchmark_after_geometry as pipeline


class BenchmarkContinuationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.repo = Path(self.temp.name).resolve() / 'repo with spaces'
        self.repo.mkdir()
        for name in pipeline.pinned_files():
            path = self.repo / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text('pinned fixture')
        self.args = argparse.Namespace(stage='queue', repo=self.repo,
            geometry_job_id=123, receipt_root=self.repo / 'output/benchmark-continuation',
            account='test-group', partition='test', gpu_type='h200nvl', eval_prompts=250)
        self.geometry = dict(id='123', name='public1k64-geometry', state='RUNNING')

    def queue(self):
        with mock.patch.object(pipeline, 'active_jobs', return_value=[self.geometry]), \
                mock.patch.object(pipeline, 'submit') as submit:
            result = pipeline.run(self.args)
        self.assertEqual(submit.call_args.args[1:3], ('benchmark', 'afterok:123'))
        return result

    def inputs(self, heldout=None):
        heldout = self.args.eval_prompts if heldout is None else heldout
        root = self.repo / 'output' / pipeline.input_name(self.args.eval_prompts)
        root.mkdir(parents=True)
        (root / 'geometry.complete').write_text('done')
        (root / 'status.json').write_text(json.dumps(dict(status='ready_for_training')))
        (root / 'request.json').write_text(json.dumps(dict(train_pairs=1000, eval_pairs=heldout, eval_samples=4)))
        (root / 'resolved-config.json').write_text(json.dumps(dict(accumulation_steps=4, updates=250,
            student_resolution=256, student_steps=10, gradient_steps=10, precision='fp32', strict_numerics=True)))
        return root

    def use_200_profile(self):
        self.args.eval_prompts = 200
        selected_config = self.repo / 'distillation/configs' / (pipeline.input_name(200) + '.json')
        selected_config.write_text('200 development fixture')

    def test_queue_pins_sources_and_only_submits_one_cpu_coordinator(self):
        record = self.queue()
        self.assertEqual(record['status'], 'complete')
        self.assertEqual(record['request']['geometry_job_id'], '123')
        self.assertIn('cluster/benchmark_after_geometry.py', record['source_sha256'])
        self.assertIn('distillation/configs/' + pipeline.INPUT_NAME + '.json', record['source_sha256'])
        with self.assertRaises(FileExistsError):
            self.queue()

    def test_queue_allows_its_subset_and_geometry_but_blocks_prior_coordinator(self):
        jobs = [self.geometry, dict(id='122', name='public1k64-subset', state='RUNNING')]
        pipeline.check_jobs(jobs, 123)
        for name in ('public1k64-cont-benchmark', 'public2k64-cont-prepare',
                     'public1k64-eval10-0', 'public1k64-pres1e-2-train'):
            with self.assertRaises(ValueError):
                pipeline.check_jobs(jobs + [dict(id='124', name=name, state='PENDING')], 123)

    def test_running_or_wrong_geometry_cannot_trigger_benchmarks(self):
        with self.assertRaisesRegex(ValueError, 'not left'):
            pipeline.check_jobs([self.geometry], 123, require_geometry_stopped=True)
        with self.assertRaisesRegex(ValueError, 'not the expected'):
            pipeline.check_jobs([dict(id='123', name='unrelated', state='RUNNING')], 123)

    def test_completed_geometry_can_be_queued_if_inputs_match(self):
        self.inputs()
        with mock.patch.object(pipeline, 'active_jobs', return_value=[]), \
                mock.patch.object(pipeline, 'submit') as submit:
            pipeline.run(self.args)
        self.assertEqual(submit.call_args.args[1:3], ('benchmark', 'afterok:123'))

    def test_source_changes_abort_before_benchmark_submission(self):
        self.queue()
        self.args.stage = 'benchmark'
        (self.repo / 'cluster/public5k64.sh').write_text('changed')
        with mock.patch.object(pipeline, 'child') as child:
            with self.assertRaisesRegex(ValueError, 'changed after'):
                pipeline.run(self.args)
        child.assert_not_called()

    def test_duplicate_output_or_runtime_is_preserved(self):
        root = self.repo / 'output' / pipeline.RUN_NAMES[0]
        root.mkdir(parents=True)
        with self.assertRaises(ValueError):
            pipeline.check_outputs(self.repo)
        root.rmdir()
        (self.repo / 'output/public1k64-dev250-runtime.json').write_text('{}')
        with self.assertRaises(ValueError):
            pipeline.check_outputs(self.repo)

    def test_wrong_development_count_fails_closed(self):
        self.inputs(heldout=500)
        with self.assertRaisesRegex(ValueError, '250 development'):
            pipeline.require_inputs(self.repo)

    def test_200_profile_rejects_250_geometry_request(self):
        self.use_200_profile()
        self.inputs(heldout=250)
        with self.assertRaisesRegex(ValueError, '200 development'):
            pipeline.require_inputs(self.repo, 200)

    def test_development_count_is_immutable_after_queue(self):
        self.queue()
        self.use_200_profile()
        self.args.stage = 'benchmark'
        with mock.patch.object(pipeline, 'child') as child:
            with self.assertRaisesRegex(ValueError, 'another request'):
                pipeline.run(self.args)
        child.assert_not_called()

    def test_environment_clears_old_paths_and_forces_approved_counts(self):
        with mock.patch.dict(os.environ, dict(PICK_PUBLIC_EVAL_PROMPTS='500', PICK_BENCHMARK_UPDATES='20',
                PICK_PUBLIC5K_INPUTS='/old', PICK_TRAIN_ACCUMULATION_STEPS='8', SBATCH_GRES='gpu:8')):
            env = pipeline.environment(self.args)
        self.assertEqual(env['PICK_PUBLIC_TRAIN_PROMPTS'], '1000')
        self.assertEqual(env['PICK_PUBLIC_EVAL_PROMPTS'], '250')
        self.assertEqual(env['PICK_BENCHMARK_UPDATES'], '10')
        self.assertEqual(env['PICK_PUBLIC_ACCUMULATION_STEPS'], '4')
        for name in ('PICK_PUBLIC5K_INPUTS', 'PICK_TRAIN_ACCUMULATION_STEPS', 'SBATCH_GRES'):
            self.assertNotIn(name, env)

    def test_submit_quotes_path_and_records_scheduler_command(self):
        calls, record = [], {}
        def runner(argv, **kwargs):
            calls.append((argv, kwargs))
            return subprocess.CompletedProcess(argv, 0, '456;cluster\n', '')
        self.assertEqual(pipeline.submit(self.args, 'benchmark', 'afterok:123', record, lambda: None,
                                         runner=runner), '456')
        argv, kwargs = calls[0]
        self.assertIn('--dependency=afterok:123', argv)
        self.assertIn('--no-requeue', argv)
        self.assertIn('--kill-on-invalid-dep=yes', argv)
        self.assertFalse(any(value.startswith('--gres') for value in argv))
        wrapped = next(value.split('=', 1)[1] for value in argv if value.startswith('--wrap='))
        self.assertEqual(shlex.split(wrapped), pipeline.command(self.args, 'benchmark'))
        self.assertEqual(record['submitted_jobs'][0]['command'], argv)
        self.assertEqual(kwargs['env']['PICK_PUBLIC_EVAL_PROMPTS'], '250')

    def test_uncertain_response_retains_pending_submission(self):
        record = {}
        def runner(argv, **kwargs):
            return subprocess.CompletedProcess(argv, 0, 'unrecognized', '')
        with self.assertRaises(RuntimeError):
            pipeline.submit(self.args, 'benchmark', 'afterok:123', record, lambda: None, runner=runner)
        self.assertIn('pending_submission', record)
        self.assertEqual(record['submission_response']['stdout'], 'unrecognized')

    def test_benchmark_and_timing_pipeline_never_submits_full_training(self):
        self.exercise_benchmark_and_timing_pipeline()

    def test_200_benchmark_and_timing_pipeline(self):
        self.use_200_profile()
        self.exercise_benchmark_and_timing_pipeline()
        self.assertFalse((self.repo / 'output/public1k64-dev250-runtime.json').exists())

    def exercise_benchmark_and_timing_pipeline(self):
        queued = self.queue()
        self.assertEqual(queued['request']['eval_prompts'], str(self.args.eval_prompts))
        config_name = 'distillation/configs/' + pipeline.input_name(self.args.eval_prompts) + '.json'
        self.assertIn(config_name, queued['source_sha256'])
        self.assertEqual([name for name in queued['source_sha256'] if name.startswith('distillation/configs/')],
                         [config_name])
        self.assertEqual(pipeline.environment(self.args)['PICK_PUBLIC_EVAL_PROMPTS'], str(self.args.eval_prompts))
        self.assertEqual(pipeline.command(self.args, 'benchmark')[-2:],
                         ['--eval-prompts', str(self.args.eval_prompts)])
        self.inputs()
        self.args.stage = 'benchmark'
        def benchmark(args, action, record, save):
            self.assertEqual(action, 'benchmark')
            record['submitted_jobs'].extend(dict(label=label, id=str(i)) for i, label in enumerate([
                'Benchmark', 'Checkpoint-10 evaluation', 'Benchmark', 'Checkpoint-10 evaluation',
                'DPO benchmark', 'Checkpoint-10 evaluation'], 600))
            return ''
        with mock.patch.object(pipeline, 'active_jobs', return_value=[]), \
                mock.patch.object(pipeline, 'child', side_effect=benchmark), \
                mock.patch.object(pipeline, 'submit') as submit:
            pipeline.run(self.args)
        self.assertEqual(submit.call_args.args[1:3], ('timing', 'afterok:601:603:605'))
        self.args.stage = 'timing'
        expected = dict(training_benchmarks_ready=True, matched_evaluation_benchmarks=True,
            scenarios=[dict(training_prompts=1000, development_prompts=self.args.eval_prompts, development_samples_per_prompt=4)])
        with mock.patch.object(pipeline, 'child', return_value=json.dumps(expected)) as child, \
                mock.patch.object(pipeline, 'submit') as submit:
            result = pipeline.run(self.args)
        self.assertEqual(child.call_args.args[1], 'timing')
        submit.assert_not_called()
        self.assertEqual(result['status'], 'complete')
        self.assertEqual(json.loads((self.repo / 'output' / pipeline.runtime_name(self.args.eval_prompts)).read_text()), expected)

    def test_200_scheduler_and_output_paths_use_selected_profile(self):
        self.use_200_profile()
        calls, record = [], {}
        def runner(argv, **kwargs):
            calls.append((argv, kwargs))
            return subprocess.CompletedProcess(argv, 0, '456\n', '')
        pipeline.submit(self.args, 'benchmark', 'afterok:123', record, lambda: None, runner=runner)
        self.assertIn('--job-name=public1k64-dev200-cont-benchmark', calls[0][0])
        self.assertEqual(calls[0][1]['env']['PICK_PUBLIC_EVAL_PROMPTS'], '200')
        root = self.repo / 'output' / pipeline.run_names(200)[0]
        root.mkdir(parents=True)
        with self.assertRaises(ValueError):
            pipeline.check_outputs(self.repo, 200)
        pipeline.check_outputs(self.repo, 250)

    def test_partial_benchmark_failure_is_retained_and_once_only(self):
        self.queue()
        self.inputs()
        self.args.stage = 'benchmark'
        def failed(args, action, record, save):
            record['submitted_jobs'].append(dict(label='Benchmark', id='888'))
            save()
            raise RuntimeError('Partial submission failure')
        with mock.patch.object(pipeline, 'active_jobs', return_value=[]), \
                mock.patch.object(pipeline, 'child', side_effect=failed), \
                mock.patch.object(pipeline, 'submit') as submit:
            with self.assertRaises(RuntimeError):
                pipeline.run(self.args)
        submit.assert_not_called()
        saved = json.loads((self.args.receipt_root / 'benchmark.status.json').read_text())
        self.assertEqual(saved['submitted_jobs'], [dict(label='Benchmark', id='888')])
        self.assertEqual(saved['status'], 'failed')
        with self.assertRaises(FileExistsError):
            pipeline.run(self.args)

    def test_child_streams_job_ids_and_keeps_stderr_separate(self):
        self.args.receipt_root.mkdir(parents=True)
        script = self.repo / 'cluster/public5k64_comparison.sh'
        script.write_text("#!/bin/bash\nprintf 'Checkpoint-10 evaluation: 999\\n'\nprintf 'warning\\n' >&2\nexit 2\n")
        record = dict(submitted_jobs=[])
        with self.assertRaises(RuntimeError):
            pipeline.child(self.args, 'benchmark', record, lambda: None)
        self.assertEqual(record['submitted_jobs'], [dict(label='Checkpoint-10 evaluation', id='999')])
        self.assertEqual((self.args.receipt_root / 'queue.child.log').read_text(), 'Checkpoint-10 evaluation: 999\n')
        self.assertEqual((self.args.receipt_root / 'queue.stderr.log').read_text(), 'warning\n')

    def test_source_symlinks_and_missing_pins_fail(self):
        target = self.repo / 'cluster/public5k64.sh'
        target.unlink()
        with self.assertRaises(ValueError):
            pipeline.source_snapshot(self.repo)
        target.symlink_to(self.repo / 'cluster/public5k64_env.sh')
        with self.assertRaises(ValueError):
            pipeline.source_snapshot(self.repo)


if __name__ == '__main__':
    unittest.main()
