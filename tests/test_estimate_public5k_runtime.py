"""Runtime estimates must use measured updates and the published resume boundary."""
import datetime
import hashlib
import json
import os
from pathlib import Path
import tempfile
import unittest

from cluster.estimate_public5k_runtime import PLANNED_SETTINGS, inspect_run, report


class RuntimeEstimateTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name).resolve()

    def run_files(self, name="run", *, dpo=False, target=625, saved=20, timings=None, weight=0.01,
                  train_prompts=5000, accumulation_steps=8, eval_prompts=500):
        root = self.root / name
        root.mkdir()
        config = dict(PLANNED_SETTINGS, updates=target, preservation_weight=weight,
                      accumulation_steps=accumulation_steps,
                      comparison_manifest_sha256="1" * 64, student_model="fixture/student",
                      student_revision="a" * 40, student_variant=None,
                      pickscore_model="fixture/pickscore", pickscore_revision="b" * 40,
                      pickscore_processor="fixture/processor", processor_revision="c" * 40)
        (root / ("dpo-config.json" if dpo else "resolved-config.json")).write_text(
            json.dumps(dict(config=config, beta=5000, pairing_policy="bank_cover", preference_source="pickscore",
                            train_prompts=train_prompts, heldout_prompts=eval_prompts) if dpo else config))
        timings = timings or [1000, 1000] + [60] * 18
        (root / "train.jsonl").write_text("".join(json.dumps({"step": i, "step_seconds": value}) + "\n"
            for i, value in enumerate(timings, 1)))
        (root / "status.json").write_text(json.dumps({"status": "benchmark_complete"}))
        if saved is not None:
            checkpoint = root / f"checkpoint-{saved:06d}"
            checkpoint.mkdir()
            for filename in ("training-state.pt", "pytorch_lora_weights.safetensors", "config.json"):
                (checkpoint / filename).write_text("fixture")
            (checkpoint / ("dpo-checkpoint.json" if dpo else "checkpoint-integrity.json")).write_text(json.dumps({"step": saved}))
            (root / "latest-checkpoint.txt").write_text(checkpoint.name + "\n")
        return root

    def test_resume_boundary_not_unsaved_log_and_warmup_removed(self):
        root = self.run_files(saved=10)
        result = inspect_run(root)
        self.assertEqual(result["last_logged_step"], 20)
        self.assertEqual(result["saved_checkpoint_step"], 10)
        self.assertEqual(result["recent_timing_observations"], 18)
        self.assertEqual(result["recent_mean_seconds_per_update"], 60)
        self.assertAlmostEqual(result["estimated_remaining_training_hours"], 615 / 60)
        self.assertIsNone(result["recorded_environment_gpu"])

    def test_2000_protocol_uses_250_updates_and_resumes_its_own_benchmark(self):
        runs = [self.run_files("pres01", target=250), self.run_files("pres005", target=250, weight=0.005),
                self.run_files("dpo", target=250, dpo=True)]
        path = runs[2] / "dpo-config.json"
        config = json.loads(path.read_text())
        config["train_prompts"] = 2000
        path.write_text(json.dumps(config))
        result = report(runs, train_prompts=2000)
        self.assertTrue(result["summary"]["three_planned_configurations_match"])
        self.assertEqual(len(result["scenarios"]), 1)
        scenario = result["scenarios"][0]
        self.assertEqual(scenario["training_prompts"], 2000)
        self.assertEqual(scenario["optimizer_updates"], 250)
        self.assertEqual(scenario["checkpoint_steps"], [200, 250])
        self.assertEqual(scenario["extra_prompt_visits_with_fixed_accumulation"], 0)
        self.assertEqual([arm["resumed_checkpoint_step"] for arm in scenario["experiments"]], [20, 20, 20])
        self.assertAlmostEqual(result["summary"]["sequential_remaining_gpu_hours"], 3 * 230 / 60)
        self.assertFalse(report(runs)["summary"]["three_planned_configurations_match"])

    def test_dpo_nested_configuration_and_hardware_metadata(self):
        root = self.run_files(dpo=True, target=100)
        (root / "environment.json").write_text(json.dumps({"gpu": "fixture GPU"}))
        result = inspect_run(root)
        self.assertEqual(result["target_updates"], 100)
        self.assertEqual(result["saved_checkpoint_step"], 20)
        self.assertEqual(result["recorded_environment_gpu"], "fixture GPU")
        self.assertAlmostEqual(result["estimated_full_training_hours"], 100 / 60)

    def test_1000_protocol_uses_four_prompt_updates_and_250_update_budget(self):
        runs = [self.run_files("pres01", target=250), self.run_files("pres005", target=250, weight=0.005),
                self.run_files("dpo", target=250, dpo=True)]
        path = runs[2] / "dpo-config.json"
        config = json.loads(path.read_text())
        config["train_prompts"] = 1000
        path.write_text(json.dumps(config))
        for root in runs:
            target = root / ("dpo-config.json" if (root / "dpo-config.json").exists() else "resolved-config.json")
            row = json.loads(target.read_text())
            (row["config"] if "config" in row else row)["accumulation_steps"] = 4
            target.write_text(json.dumps(row))
        result = report(runs, train_prompts=1000)
        self.assertTrue(result["summary"]["three_planned_configurations_match"])
        scenario, = result["scenarios"]
        self.assertEqual(scenario["training_prompts"], 1000)
        self.assertEqual(scenario["prompts_per_update"], 4)
        self.assertEqual(scenario["optimizer_updates"], 250)
        self.assertEqual(scenario["checkpoint_steps"], [200, 250])
        self.assertEqual(scenario["extra_prompt_visits_with_fixed_accumulation"], 0)
        self.assertEqual([arm["resumed_checkpoint_step"] for arm in scenario["experiments"]], [20, 20, 20])
        self.assertEqual([arm["total_evaluation_executions"] for arm in scenario["experiments"]], [3, 3, 2])
        self.assertAlmostEqual(result["summary"]["sequential_remaining_gpu_hours"], 3 * 230 / 60)
        self.assertFalse(report(runs, train_prompts=2000)["summary"]["three_planned_configurations_match"])

    def test_duplicate_last_wins_partial_and_invalid_timings_excluded(self):
        root = self.run_files()
        with (root / "train.jsonl").open("a") as stream:
            stream.write(json.dumps({"step": 20, "step_seconds": 120}) + "\n")
            for step, time in [(21, 0), (22, -1), (23, float("nan")), (24, True)]:
                stream.write(json.dumps({"step": step, "step_seconds": time}) + "\n")
            stream.write('{"step":25,')
        result = inspect_run(root)
        self.assertEqual(result["unique_logged_updates"], 24)
        self.assertEqual(result["duplicate_log_steps"], 1)
        self.assertEqual(result["ignored_log_records"], 1)
        self.assertEqual(result["recent_timing_observations"], 18)
        self.assertEqual(result["recent_mean_seconds_per_update"], (17 * 60 + 120) / 18)
        json.dumps(result, allow_nan=False)

    def test_no_timings_or_missing_config_do_not_invent_estimates(self):
        result = report([self.root / "missing"])
        self.assertIsNone(result["runs"][0]["estimated_remaining_training_hours"])
        self.assertFalse(result["summary"]["all_runs_have_estimates"])
        self.assertIsNone(result["summary"]["sequential_remaining_gpu_hours"])
        root = self.run_files()
        (root / "resolved-config.json").write_text('{"updates": true}')
        self.assertIsNone(inspect_run(root)["estimated_full_training_hours"])

    def test_missing_state_or_foreign_marker_never_count_as_resumable(self):
        root = self.run_files()
        (root / "checkpoint-000020" / "training-state.pt").unlink()
        self.assertIsNone(inspect_run(root)["estimated_remaining_training_hours"])
        (root / "latest-checkpoint.txt").write_text(str(self.root / "other"))
        self.assertIsNone(inspect_run(root)["saved_checkpoint_step"])

    def test_no_checkpoint_estimate_restarts_at_zero_and_all_run_totals(self):
        runs = [self.run_files("pres01", saved=None), self.run_files("pres005", saved=None, weight=0.005),
                self.run_files("dpo", saved=None, dpo=True)]
        result = report(runs)
        self.assertTrue(result["summary"]["all_runs_have_estimates"])
        self.assertTrue(result["summary"]["three_planned_configurations_match"])
        self.assertEqual(result["runs"][0]["saved_checkpoint_step"], 0)
        self.assertAlmostEqual(result["summary"]["sequential_remaining_gpu_hours"], 3 * 625 / 60)
        self.assertAlmostEqual(result["summary"]["ideal_parallel_remaining_wall_hours"], 625 / 60)

    def test_mismatched_data_or_old_minimum_blocks_combined_budget(self):
        runs = [self.run_files("pres01"), self.run_files("pres005", weight=0.005), self.run_files("dpo", dpo=True)]
        cfg_path = runs[0] / "resolved-config.json"
        cfg = json.loads(cfg_path.read_text())
        for key, value in [("min_teacher_samples", 16), ("comparison_manifest_sha256", "different")]:
            with self.subTest(key=key):
                cfg_path.write_text(json.dumps(dict(cfg, **{key: value})))
                result = report(runs)
                self.assertTrue(result["summary"]["all_runs_have_estimates"])
                self.assertFalse(result["summary"]["three_planned_configurations_match"])
                self.assertIsNone(result["summary"]["sequential_remaining_gpu_hours"])

    def test_recent_window_and_sparse_invalid_timings(self):
        root = self.run_files(timings=[1000, 1000] + [10] * 30 + [20] * 20)
        result = inspect_run(root)
        self.assertEqual(result["recent_timing_steps"], list(range(33, 53)))
        self.assertEqual(result["recent_mean_seconds_per_update"], 20)
        sparse = self.run_files("sparse", timings=[60, 60, 0, 0, 120])
        result = inspect_run(sparse)
        self.assertEqual(result["warmup_updates_excluded"], 0)
        self.assertEqual(result["recent_timing_observations"], 3)

    def test_invalid_receipt_and_finished_run(self):
        root = self.run_files(saved=625)
        self.assertEqual(inspect_run(root)["estimated_remaining_training_hours"], 0)
        (root / "checkpoint-000625" / "checkpoint-integrity.json").write_text('{"step":')
        self.assertIsNone(inspect_run(root)["saved_checkpoint_step"])

    def test_checkpoint_directory_and_receipt_must_agree(self):
        for dpo in (False, True):
            with self.subTest(dpo=dpo):
                root = self.run_files("dpo" if dpo else "ot", dpo=dpo)
                receipt = "dpo-checkpoint.json" if dpo else "checkpoint-integrity.json"
                (root / "checkpoint-000020" / receipt).write_text(json.dumps({"step": 200}))
                self.assertIsNone(inspect_run(root)["saved_checkpoint_step"])

    def three_runs(self):
        return [self.run_files("pres01"), self.run_files("pres005", weight=0.005),
                self.run_files("dpo", dpo=True)]

    def one_k_runs(self, step=10, eval_prompts=500):
        settings = dict(target=250, saved=step, timings=[1000, 1000] + [60] * (step - 2),
                        train_prompts=1000, accumulation_steps=4, eval_prompts=eval_prompts)
        return [self.run_files("pres01", **settings), self.run_files("pres005", weight=0.005, **settings),
                self.run_files("dpo", dpo=True, **settings)]

    def seal_evaluation(self, root):
        names = ("evaluation.jsonl", "evaluation-report.json", "evaluation-contract.json", "status.json")
        (root / "evaluation-integrity.json").write_text(json.dumps({"sha256": {
            name: hashlib.sha256((root / name).read_bytes()).hexdigest() for name in names}}))

    def evaluation_files(self, run, *, seconds=360, step=20, samples=4, status="complete", eval_prompts=500):
        root = self.root / (run.name + "-evaluation") / f"checkpoint-{step:06d}"
        root.mkdir(parents=True)
        request = root.parent / "trajectory-request.json"
        if not request.exists():
            request.write_text(json.dumps(dict(run=str(run.resolve()), steps=[step])))
        training = inspect_run(run)
        source = self.root / "source"
        names = ("data/comparisons.jsonl", "geometry.pt", "comparison-features.pt",
                 "request.json", "train-prompts.jsonl")
        contract = dict(source=str(source), adapter=str(run / f"checkpoint-{step:06d}"),
                        source_sha256={str(source / name): "1" * 64 for name in names},
                        heldout_prompts=eval_prompts, samples_per_prompt=samples,
                        **training["evaluation_configuration"], sampler="DDIM-eta0",
                        noise_seed_namespace="heldout-evaluation", noise_generation="CPU float32",
                        vae_precision="float32", numerical_policy_version=1,
                        preprocess={"resolution": 256})
        (root / "evaluation-contract.json").write_text(json.dumps(contract))
        (root / "status.json").write_text(json.dumps(dict(status=status, seconds=seconds)))
        (root / "evaluation-report.json").write_text(json.dumps(dict(heldout_prompts=eval_prompts, samples_per_prompt=samples)))
        rows = [dict(prompt_id=i, samples=[dict(seed=100 * i + j, original_pickscore=17., adapted_pickscore=18.)
                                         for j in range(samples)]) for i in range(eval_prompts)]
        (root / "evaluation.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
        self.seal_evaluation(root)
        return root

    def test_scenarios_include_two_or_four_evaluations_without_inventing_full_runtime(self):
        runs = self.three_runs()
        evaluations = [self.evaluation_files(run) for run in runs]
        result = report(runs, evaluation_benchmarks=evaluations)
        self.assertTrue(result["matched_evaluation_benchmarks"])
        smaller, larger = result["scenarios"]
        self.assertEqual(smaller["optimizer_updates"], 313)
        self.assertEqual(smaller["checkpoint_steps"], [200, 313])
        self.assertEqual(smaller["prompt_visits_with_fixed_accumulation"], 2504)
        self.assertEqual(smaller["extra_prompt_visits_with_fixed_accumulation"], 4)
        self.assertEqual(larger["checkpoint_steps"], [200, 400, 600, 625])
        self.assertEqual(larger["extra_prompt_visits_with_fixed_accumulation"], 0)
        self.assertEqual([arm["total_evaluation_executions"] for arm in smaller["experiments"]], [3, 3, 2])
        self.assertEqual([arm["total_evaluation_executions"] for arm in larger["experiments"]], [5, 5, 4])
        self.assertAlmostEqual(larger["sequential_remaining_training_plus_evaluation_gpu_hours"], 3 * 605 / 60 + 1.4)
        self.assertAlmostEqual(smaller["sequential_training_plus_evaluation_gpu_hours"], 3 * 313 / 60 + .8)
        self.assertAlmostEqual(larger["sequential_training_plus_evaluation_gpu_hours"], 3 * 625 / 60 + 1.4)
        self.assertAlmostEqual(larger["ideal_parallel_training_plus_evaluation_wall_hours"], 625 / 60 + .5)
        self.assertIsNone(larger["estimated_entire_campaign_gpu_hours"])
        self.assertIsNone(larger["experiments"][0]["training_startup_hours"])
        self.assertIsNone(smaller["shared_preparation"]["subset_preparation_gpu_hours"])
        self.assertIn("true 2500-prompt subset", smaller["shared_preparation"]["note"])

    def test_unmeasured_evaluation_is_unknown_and_never_zero(self):
        result = report(self.three_runs())
        self.assertFalse(result["matched_evaluation_benchmarks"])
        for scenario in result["scenarios"]:
            self.assertIsNotNone(scenario["sequential_training_gpu_hours"])
            self.assertIsNone(scenario["sequential_training_plus_evaluation_gpu_hours"])
            self.assertIsNone(scenario["experiments"][0]["estimated_checkpoint_evaluation_gpu_hours"])

    def test_evaluation_requires_full_four_sample_protocol_and_completion(self):
        runs = self.three_runs()
        evaluations = [self.evaluation_files(run) for run in runs]
        first = evaluations[0]
        contract_path = first / "evaluation-contract.json"
        contract = json.loads(contract_path.read_text())
        for patch in (dict(samples_per_prompt=2), dict(heldout_prompts=50),
                      dict(generation=dict(contract["generation"], student_steps=20)),
                      dict(scorer=dict(contract["scorer"], pickscore_revision="wrong"))):
            with self.subTest(patch=patch):
                contract_path.write_text(json.dumps(dict(contract, **patch)))
                self.seal_evaluation(first)
                result = report(runs, evaluation_benchmarks=evaluations)
                self.assertFalse(result["matched_evaluation_benchmarks"])
                self.assertIsNone(result["scenarios"][1]["sequential_training_plus_evaluation_gpu_hours"])
        contract_path.write_text(json.dumps(contract))
        (first / "status.json").write_text(json.dumps(dict(status="running", seconds=360)))
        self.seal_evaluation(first)
        self.assertFalse(report(runs, evaluation_benchmarks=evaluations)["matched_evaluation_benchmarks"])

    def test_evaluation_hash_and_cross_arm_source_and_noise_agreement(self):
        runs = self.three_runs()
        evaluations = [self.evaluation_files(run) for run in runs]
        first = evaluations[0]
        status_path = first / "status.json"
        status_path.write_text(json.dumps(dict(status="complete", seconds=999)))
        result = report(runs, evaluation_benchmarks=evaluations)
        self.assertFalse(result["matched_evaluation_benchmarks"])
        self.assertIn("integrity differs", result["evaluation_benchmarks"][0]["warnings"][0])
        self.seal_evaluation(first)
        contract_path = first / "evaluation-contract.json"
        contract = json.loads(contract_path.read_text())
        changed = dict(contract, source_sha256=dict(contract["source_sha256"]))
        changed["source_sha256"][str(Path(contract["source"]) / "geometry.pt")] = "2" * 64
        contract_path.write_text(json.dumps(changed))
        self.seal_evaluation(first)
        result = report(runs, evaluation_benchmarks=evaluations)
        self.assertFalse(result["matched_evaluation_benchmarks"])
        self.assertIsNone(result["scenarios"][1]["sequential_training_plus_evaluation_gpu_hours"])
        contract_path.write_text(json.dumps(contract))
        rows_path = first / "evaluation.jsonl"
        rows = [json.loads(line) for line in rows_path.read_text().splitlines()]
        rows[0]["samples"][0]["seed"] = 999999
        rows_path.write_text("".join(json.dumps(row) + "\n" for row in rows))
        self.seal_evaluation(first)
        self.assertFalse(report(runs, evaluation_benchmarks=evaluations)["matched_evaluation_benchmarks"])

    def test_evaluation_trajectory_uses_only_selected_benchmark_and_checks_run_arity(self):
        runs = self.three_runs()
        evaluations = [self.evaluation_files(run) for run in runs]
        self.evaluation_files(runs[0], seconds=720, step=200)
        result = report(runs, evaluation_benchmarks=[path.parent for path in evaluations])
        self.assertTrue(result["matched_evaluation_benchmarks"])
        self.assertEqual(result["evaluation_benchmarks"][0]["measured_seconds_per_checkpoint"], 360)
        self.assertEqual(result["evaluation_benchmarks"][0]["completed_evaluations"], 1)
        with self.assertRaisesRegex(ValueError, "one --evaluation-benchmarks"):
            report(runs, evaluation_benchmarks=evaluations[:1])

    def test_scenario_projection_requires_enough_training_measurements(self):
        runs = self.three_runs()
        (runs[0] / "train.jsonl").write_text(json.dumps(dict(step=1, step_seconds=60)) + "\n")
        result = report(runs)
        self.assertFalse(result["training_benchmarks_ready"])
        self.assertIsNone(result["scenarios"][0]["sequential_training_gpu_hours"])

    def workflow_receipt(self, run):
        training = inspect_run(run)
        step = training['saved_checkpoint_step']
        recorded = step * 60
        root = self.root / "timing" / run.name
        root.mkdir(parents=True, exist_ok=True)
        path = root / "training-fixture.json"
        receipt = dict(schema_version=1, phase="benchmark", status="complete", exit_code=0,
                       method="diffusion_dpo" if run.name == "dpo" else "ot",
                       scope="preparation_and_training" if run.name == "dpo" else "training",
                       finished_utc="2026-12-01T12:00:00+00:00",
                       run_identity=hashlib.sha256(str(run.resolve()).encode()).hexdigest(),
                       comparison_manifest_sha256="1" * 64,
                       settings=dict(training["settings"], updates=training['target_updates'], student_resolution=256),
                       updates=dict(new_step_count=step, timed_step_count=step,
                                    before_last_step=0, after_last_step=step, recorded_update_seconds=recorded),
                       allocation_seconds=recorded + 302, child_wall_seconds=recorded + 300, unaccounted_child_seconds=300,
                       gpu=dict(name="fixture GPU"))
        path.write_text(json.dumps(receipt))
        return path

    def test_observed_wrapper_overhead_is_bound_to_data_and_run(self):
        runs = self.three_runs()
        evaluations = [self.evaluation_files(run) for run in runs]
        receipts = [self.workflow_receipt(run) for run in runs]
        result = report(runs, evaluation_benchmarks=evaluations, timing_root=self.root / "timing")
        self.assertEqual(result["training_workflow_timings"][0]["hardware"]["name"], "fixture GPU")
        larger = result["scenarios"][1]
        self.assertAlmostEqual(larger["sequential_remaining_training_evaluation_and_one_observed_overhead_gpu_hours"],
                               3 * 605 / 60 + 1.4 + .25)
        self.assertIsNone(larger["estimated_entire_campaign_gpu_hours"])
        receipt = json.loads(receipts[0].read_text())
        for patch in (dict(run_identity="wrong"), dict(comparison_manifest_sha256="2" * 64),
                      dict(unaccounted_child_seconds=1), dict(child_wall_seconds=float("nan")),
                      dict(status="failed")):
            with self.subTest(patch=patch):
                receipts[0].write_text(json.dumps(dict(receipt, **patch)))
                result = report(runs, evaluation_benchmarks=evaluations, timing_root=self.root / "timing")
                self.assertIsNone(result["training_workflow_timings"][0]["measured_combined_overhead_seconds"])
                self.assertIsNone(result["scenarios"][1]["sequential_remaining_training_evaluation_and_one_observed_overhead_gpu_hours"])

    def evaluation_workflow_receipt(self, run, evaluation, *, reused=False):
        training_receipt = self.workflow_receipt(run)
        record = json.loads(training_receipt.read_text())
        base = datetime.datetime(2026, 12, 1, tzinfo=datetime.timezone.utc).timestamp()
        start = base + (600 if reused else 0)
        record.update(phase="checkpoint-evaluation", scope="checkpoint_evaluation",
                      started_utc=datetime.datetime.fromtimestamp(start, datetime.timezone.utc).isoformat(),
                      finished_utc=datetime.datetime.fromtimestamp(start + 481, datetime.timezone.utc).isoformat(),
                      child_wall_seconds=480, allocation_seconds=481)
        path = training_receipt.parent / "checkpoint-evaluation-fixture.json"
        path.write_text(json.dumps(record))
        step = int(evaluation.name.removeprefix('checkpoint-'))
        (evaluation.parent / "trajectory-request.json").write_text(json.dumps(dict(run=str(run), steps=[step])))
        for filename, elapsed in (("status.json", 360), ("evaluation-integrity.json", 470)):
            os.utime(evaluation / filename, (base + elapsed, base + elapsed))
        return path

    def test_fresh_evaluation_wrapper_includes_validation_and_sealing_time(self):
        runs = self.three_runs()
        evaluations = [self.evaluation_files(run) for run in runs]
        for run, evaluation in zip(runs, evaluations):
            self.evaluation_workflow_receipt(run, evaluation)
        result = report(runs, evaluation_benchmarks=evaluations, timing_root=self.root / "timing")
        for evaluation in result["evaluation_benchmarks"]:
            self.assertEqual(evaluation["measured_seconds_per_checkpoint"], 480)
            self.assertEqual(evaluation["measured_inner_seconds_per_checkpoint"], 360)
            self.assertEqual(evaluation["timing_scope"], "fresh_checkpoint_workflow")
            self.assertEqual(evaluation["hardware"]["name"], "fixture GPU")
        self.assertAlmostEqual(result["scenarios"][1]["sequential_training_plus_evaluation_gpu_hours"],
                               3 * 625 / 60 + 14 * 480 / 3600)

    def test_reused_evaluation_is_not_a_fast_generation_benchmark(self):
        runs = self.three_runs()
        evaluations = [self.evaluation_files(run) for run in runs]
        for run, evaluation in zip(runs, evaluations):
            self.evaluation_workflow_receipt(run, evaluation, reused=True)
        result = report(runs, evaluation_benchmarks=evaluations, timing_root=self.root / "timing")
        self.assertTrue(result["matched_evaluation_benchmarks"])
        for evaluation in result["evaluation_benchmarks"]:
            self.assertEqual(evaluation["measured_seconds_per_checkpoint"], 360)
            self.assertEqual(evaluation["timing_scope"], "evaluator_inner")
            self.assertIsNone(evaluation["workflow_receipt"])
            self.assertTrue(any("reused" in warning for warning in evaluation["warnings"]))

    def test_ten_update_benchmarks_resume_240_updates_and_use_fresh_full_evaluation_timing(self):
        runs = self.one_k_runs()
        evaluations = [self.evaluation_files(run, step=10) for run in runs]
        for run, evaluation in zip(runs, evaluations):
            self.evaluation_workflow_receipt(run, evaluation)
        result = report(runs, train_prompts=1000, benchmark_updates=10,
            evaluation_benchmarks=[path.parent for path in evaluations], timing_root=self.root / 'timing')
        self.assertEqual(result['benchmark_updates'], 10)
        self.assertTrue(result['training_benchmarks_ready'])
        self.assertTrue(result['matched_evaluation_benchmarks'])
        self.assertEqual([row['recent_timing_observations'] for row in result['runs']], [8, 8, 8])
        self.assertEqual([row['remaining_updates_from_saved_checkpoint'] for row in result['runs']], [240] * 3)
        self.assertAlmostEqual(result['summary']['sequential_remaining_gpu_hours'], 3 * 240 / 60)
        scenario, = result['scenarios']
        self.assertEqual(scenario['optimizer_updates'], 250)
        self.assertEqual(scenario['checkpoint_steps'], [200, 250])
        self.assertEqual([arm['resumed_checkpoint_step'] for arm in scenario['experiments']], [10] * 3)
        self.assertTrue(any('step 10 benchmark' in caveat for caveat in scenario['caveats']))
        self.assertFalse(any('step 20 benchmark' in caveat for caveat in scenario['caveats']))
        self.assertAlmostEqual(scenario['sequential_remaining_training_plus_evaluation_gpu_hours'],
                               3 * 240 / 60 + 8 * 480 / 3600)
        for row in result['evaluation_benchmarks']:
            self.assertEqual(row['timing_scope'], 'fresh_checkpoint_workflow')
            self.assertEqual(row['measured_seconds_per_checkpoint'], 480)
        self.assertEqual([row['measured_combined_overhead_seconds'] for row in result['training_workflow_timings']],
                         [300] * 3)

    def test_ten_update_benchmark_rejects_old_evaluation_and_conflicting_request_or_adapter(self):
        runs = self.one_k_runs()
        old = [self.evaluation_files(run, step=20) for run in runs]
        result = report(runs, train_prompts=1000, benchmark_updates=10, evaluation_benchmarks=old)
        self.assertFalse(result['matched_evaluation_benchmarks'])
        self.assertTrue(any('step 10' in message for message in result['evaluation_benchmarks'][0]['warnings']))
        current = [self.evaluation_files(run, step=10) for run in runs]
        # Current files do not override an old trajectory request.
        result = report(runs, train_prompts=1000, benchmark_updates=10,
                        evaluation_benchmarks=[path.parent for path in current])
        self.assertFalse(result['matched_evaluation_benchmarks'])
        for run, path in zip(runs, current):
            (path.parent / 'trajectory-request.json').write_text(json.dumps(dict(run=str(run), steps=[10])))
        contract_path = current[0] / 'evaluation-contract.json'
        contract = json.loads(contract_path.read_text())
        contract['adapter'] = str(runs[0] / 'checkpoint-000020')
        contract_path.write_text(json.dumps(contract))
        self.seal_evaluation(current[0])
        result = report(runs, train_prompts=1000, benchmark_updates=10, evaluation_benchmarks=current)
        self.assertFalse(result['matched_evaluation_benchmarks'])
        self.assertTrue(any('selected 10-update' in message for message in result['evaluation_benchmarks'][0]['warnings']))

    def test_selected_cap_controls_readiness_and_training_wrapper_boundary(self):
        runs = self.one_k_runs()
        self.assertTrue(report(runs, train_prompts=1000, benchmark_updates=10)['training_benchmarks_ready'])
        self.assertFalse(report(runs, train_prompts=1000, benchmark_updates=20)['training_benchmarks_ready'])
        receipts = [self.workflow_receipt(run) for run in runs]
        record = json.loads(receipts[0].read_text())
        record['updates']['after_last_step'] = 20
        receipts[0].write_text(json.dumps(record))
        result = report(runs, train_prompts=1000, benchmark_updates=10, timing_root=self.root / 'timing')
        self.assertIsNone(result['training_workflow_timings'][0]['measured_combined_overhead_seconds'])
        self.assertEqual(result['training_workflow_timings'][1]['measured_combined_overhead_seconds'], 300)
        for value in (0, 5, 15, True, 10.0):
            with self.subTest(benchmark_updates=value), self.assertRaisesRegex(ValueError, '10 or 20'):
                report(runs, train_prompts=1000, benchmark_updates=value)

    def test_250_development_prompts_match_across_three_methods_and_timing(self):
        runs = self.one_k_runs(eval_prompts=250)
        evaluations = [self.evaluation_files(run, step=10, eval_prompts=250) for run in runs]
        for run, evaluation in zip(runs, evaluations):
            self.evaluation_workflow_receipt(run, evaluation)
        result = report(runs, train_prompts=1000, eval_prompts=250, benchmark_updates=10,
                        evaluation_benchmarks=evaluations, timing_root=self.root / 'timing')
        self.assertTrue(result['training_benchmarks_ready'])
        self.assertTrue(result['matched_evaluation_benchmarks'])
        self.assertEqual(result['development_prompts'], 250)
        scenario, = result['scenarios']
        self.assertEqual(scenario['development_prompts'], 250)
        self.assertEqual(scenario['development_samples_per_prompt'], 4)
        self.assertEqual(scenario['optimizer_updates'], 250)
        self.assertEqual(scenario['checkpoint_steps'], [200, 250])
        self.assertEqual([row['remaining_updates_from_saved_checkpoint'] for row in result['runs']], [240] * 3)
        self.assertEqual([row['timing_scope'] for row in result['evaluation_benchmarks']],
                         ['fresh_checkpoint_workflow'] * 3)
        old_protocol = report(runs, train_prompts=1000, eval_prompts=500, benchmark_updates=10,
                              evaluation_benchmarks=evaluations)
        self.assertFalse(old_protocol['summary']['three_planned_configurations_match'])
        self.assertFalse(old_protocol['matched_evaluation_benchmarks'])

    def test_development_count_cannot_accept_old_evaluations_or_truncated_rows(self):
        runs = self.one_k_runs(eval_prompts=250)
        evaluations = [self.evaluation_files(run, step=10, eval_prompts=500) for run in runs]
        result = report(runs, train_prompts=1000, eval_prompts=250, benchmark_updates=10,
                        evaluation_benchmarks=evaluations)
        self.assertFalse(result['matched_evaluation_benchmarks'])
        self.assertTrue(any('all 250 development prompts' in message
                            for message in result['evaluation_benchmarks'][0]['warnings']))
        for root in evaluations:
            for filename in ('evaluation-contract.json', 'evaluation-report.json'):
                path = root / filename
                value = json.loads(path.read_text())
                value['heldout_prompts'] = 250
                path.write_text(json.dumps(value))
            path = root / 'evaluation.jsonl'
            path.write_text('\n'.join(path.read_text().splitlines()[:249]) + '\n')
            self.seal_evaluation(root)
        result = report(runs, train_prompts=1000, eval_prompts=250, benchmark_updates=10,
                        evaluation_benchmarks=evaluations)
        self.assertFalse(result['matched_evaluation_benchmarks'])
        self.assertTrue(any('rows do not contain all 250' in message
                            for message in result['evaluation_benchmarks'][0]['warnings']))
        for value in (0, 1, 249, True, 250.0):
            with self.subTest(eval_prompts=value), self.assertRaisesRegex(ValueError, '200, 250 or 500'):
                report(runs, train_prompts=1000, eval_prompts=value)
        with self.assertRaisesRegex(ValueError, 'requires 1000'):
            report(runs, train_prompts=2000, eval_prompts=250)

    def test_200_development_prompts_match_timing_and_reject_stale_250_evaluation(self):
        runs = self.one_k_runs(eval_prompts=200)
        evaluations = [self.evaluation_files(run, step=10, eval_prompts=200) for run in runs]
        for run, evaluation in zip(runs, evaluations):
            self.evaluation_workflow_receipt(run, evaluation)
        result = report(runs, train_prompts=1000, eval_prompts=200, benchmark_updates=10,
                        evaluation_benchmarks=evaluations, timing_root=self.root / 'timing')
        self.assertTrue(result['training_benchmarks_ready'])
        self.assertTrue(result['matched_evaluation_benchmarks'])
        self.assertEqual(result['development_prompts'], 200)
        scenario, = result['scenarios']
        self.assertEqual((scenario['training_prompts'], scenario['development_prompts'],
                          scenario['development_samples_per_prompt']), (1000, 200, 4))
        self.assertEqual(scenario['optimizer_updates'], 250)
        self.assertEqual(scenario['checkpoint_steps'], [200, 250])
        self.assertEqual([row['remaining_updates_from_saved_checkpoint'] for row in result['runs']], [240] * 3)
        self.assertEqual(result['evaluation_benchmarks'][0]['timing_scope'], 'fresh_checkpoint_workflow')
        self.assertAlmostEqual(scenario['sequential_remaining_training_plus_evaluation_gpu_hours'],
                               3 * 240 / 60 + 8 * 480 / 3600)
        # Re-seal a stale 250-prompt result: an otherwise valid receipt cannot
        # authorize a smaller development comparison simply by truncating rows.
        for name in ('evaluation-contract.json', 'evaluation-report.json'):
            path = evaluations[0] / name
            document = json.loads(path.read_text())
            document['heldout_prompts'] = 250
            path.write_text(json.dumps(document))
        self.seal_evaluation(evaluations[0])
        rejected = report(runs, train_prompts=1000, eval_prompts=200, benchmark_updates=10,
                          evaluation_benchmarks=evaluations, timing_root=self.root / 'timing')
        self.assertFalse(rejected['matched_evaluation_benchmarks'])
        self.assertIsNone(rejected['scenarios'][0]['sequential_remaining_training_plus_evaluation_gpu_hours'])
        self.assertTrue(any('all 200 development prompts' in warning
                            for warning in rejected['evaluation_benchmarks'][0]['warnings']))
        with self.assertRaisesRegex(ValueError, '200-development-prompt profile requires 1000'):
            report(runs, train_prompts=5000, eval_prompts=200)


if __name__ == "__main__":
    unittest.main()
