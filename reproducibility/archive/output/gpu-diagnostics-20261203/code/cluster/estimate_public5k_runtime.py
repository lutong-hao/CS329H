#!/usr/bin/env python3
"""Read saved benchmark timings without loading models or modifying run artifacts."""
import argparse
import datetime
import hashlib
import json
import math
from pathlib import Path
import re
import statistics


EXCLUSIONS = ["data preparation", "geometry preparation", "model loading and conditioning",
              "checkpoint I/O", "evaluation", "queueing"]
GENERATION_KEYS = ("student_model", "student_revision", "student_variant", "student_resolution",
                   "student_steps", "student_guidance", "precision", "strict_numerics", "seed")
SCORER_KEYS = ("pickscore_model", "pickscore_revision", "pickscore_processor", "processor_revision")
EVALUATION_FILES = ("evaluation.jsonl", "evaluation-report.json", "evaluation-contract.json", "status.json")
SHARED_SOURCE_FILES = ("data/comparisons.jsonl", "geometry.pt", "comparison-features.pt",
                       "request.json", "train-prompts.jsonl")
EVALUATION_IDENTITY_KEYS = ("generation", "scorer", "sampler", "noise_seed_namespace",
                          "noise_generation", "vae_precision", "numerical_policy_version", "preprocess")
PLANNED_SETTINGS = dict(updates=625, min_teacher_samples=14, teacher_samples=32,
    variable_teacher_samples=True, geometry_anchors="balanced_fill", geometry_anchor_total=64,
    precision="fp32", strict_numerics=True, student_resolution=256, student_steps=10,
    student_guidance=7.5, gradient_steps=10, lora_rank=8, accumulation_steps=8,
    prompt_sampling="shuffled_epochs", learning_rate=1e-5, max_grad_norm=1., seed=329,
    checkpoint_every=200, teacher_image_policy="student_resolution")


def read_json(path, warnings):
    if not path.is_file():
        return None
    try:
        value = json.loads(path.read_text())
        if not isinstance(value, dict):
            raise ValueError("expected a JSON object")
        return value
    except (OSError, ValueError) as error:
        warnings.append(f"Cannot read {path.name}: {error}")
        return None


def positive_integer(value):
    return type(value) is int and value > 0


def saved_step(root, dpo, warnings):
    marker = root / "latest-checkpoint.txt"
    if not marker.exists():
        warnings.append("No published checkpoint marker; remaining estimate assumes restart from update zero.")
        return 0
    try:
        text = marker.read_text().strip()
        if not text:
            raise ValueError("empty checkpoint marker")
        checkpoint = Path(text)
        checkpoint = checkpoint if checkpoint.is_absolute() else root / checkpoint
        checkpoint = checkpoint.resolve()
        if checkpoint.parent != root.resolve():
            raise ValueError("checkpoint marker does not name a direct child of this run")
        name = "dpo-checkpoint.json" if dpo else "checkpoint-integrity.json"
        receipt = read_json(checkpoint / name, warnings)
        if receipt is None or not positive_integer(receipt.get("step")):
            raise ValueError("checkpoint receipt lacks a positive integer step")
        match = re.fullmatch(r"checkpoint-(\d+)", checkpoint.name)
        if match is None or int(match.group(1)) != receipt["step"]:
            raise ValueError("checkpoint directory and receipt steps disagree")
        for name in ("training-state.pt", "pytorch_lora_weights.safetensors", "config.json"):
            if not (checkpoint / name).is_file():
                raise ValueError(f"checkpoint is missing {name}")
        # Read only metadata here. Resume launchers separately validate file hashes.
        return receipt["step"]
    except (OSError, ValueError) as error:
        warnings.append(f"Cannot determine resumable checkpoint step: {error}")
        return None


def inspect_run(root, *, window=20, warmup=2, train_prompts=5000, eval_prompts=500):
    root = Path(root)
    warnings = []
    dpo = (root / "dpo-config.json").is_file()
    config_source = "dpo-config.json" if dpo else "resolved-config.json"
    raw_config = read_json(root / config_source, warnings)
    cfg = raw_config.get("config") if dpo and raw_config else raw_config
    if not isinstance(cfg, dict):
        cfg = {}
    target = cfg.get("updates")
    if not positive_integer(target):
        target = None
        warnings.append("Configured update target unavailable; no default training budget is assumed.")
    status = read_json(root / "status.json", warnings)
    environment = read_json(root / "environment.json", warnings) or {}
    if not environment.get("gpu"):
        warnings.append("Training GPU model is not recorded here; confirm it in the actual benchmark job log.")
    else:
        warnings.append("Environment GPU metadata may come from geometry preparation; confirm the actual benchmark job GPU separately.")
    role = "diffusion_dpo" if dpo else f"ot_preservation_{cfg.get('preservation_weight')}"
    expected_accumulation = 4 if train_prompts == 1000 else 8
    expected_settings = dict(PLANNED_SETTINGS, updates=train_prompts // expected_accumulation,
                             accumulation_steps=expected_accumulation)
    settings_mismatches = [key for key, value in expected_settings.items() if cfg.get(key) != value]
    if dpo:
        settings_mismatches += [key for key, value in dict(beta=5000, pairing_policy="bank_cover",
            preference_source="pickscore", train_prompts=train_prompts, heldout_prompts=eval_prompts).items()
            if not raw_config or raw_config.get(key) != value]
    elif cfg.get("preservation_weight") not in (0.01, 0.005):
        settings_mismatches.append("preservation_weight")
    records = {}
    duplicate_steps = invalid_lines = 0
    log = root / "train.jsonl"
    if log.is_file():
        for line in log.read_text().splitlines():
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except ValueError:
                invalid_lines += 1
                continue
            if not isinstance(record, dict) or not positive_integer(record.get("step")):
                invalid_lines += 1
                continue
            step = record["step"]
            duplicate_steps += step in records
            records[step] = record
    ordered = [records[step] for step in sorted(records)]
    def valid_timing(row):
        return type(row.get("step_seconds")) in (int, float) and math.isfinite(
            row["step_seconds"]) and row["step_seconds"] > 0
    post_warmup = [row for row in ordered[warmup:] if valid_timing(row)]
    warmup_excluded = warmup if len(post_warmup) >= 3 else 0
    timed = post_warmup if warmup_excluded else [row for row in ordered if valid_timing(row)]
    recent = timed[-window:]
    times = [row["step_seconds"] for row in recent]
    mean = statistics.mean(times) if times else None
    median = statistics.median(times) if times else None
    checkpoint_step = saved_step(root, dpo, warnings)
    if target is not None and checkpoint_step is not None and checkpoint_step > target:
        warnings.append("Published checkpoint exceeds the configured target; remaining estimate unavailable.")
        checkpoint_step = None
    if len(times) < 5:
        warnings.append("Fewer than five usable update timings; wait for the benchmark before budgeting a full run.")
    if invalid_lines:
        warnings.append("Ignored malformed log records (including any partially written trailing record).")
    remaining = max(0, target - checkpoint_step) if target is not None and checkpoint_step is not None else None
    full_hours = target * mean / 3600 if target is not None and mean is not None else None
    remaining_hours = remaining * mean / 3600 if remaining is not None and mean is not None else None
    return {
        "run": str(root), "status": status.get("status") if status else "not_available",
        "recorded_environment_gpu": environment.get("gpu"), "config_source": config_source,
        "experiment_role": role, "matches_planned_settings": not settings_mismatches,
        "settings_mismatches": settings_mismatches,
        "configured_comparison_manifest_sha256": cfg.get("comparison_manifest_sha256"),
        "expected_development_prompts": eval_prompts,
        "settings": {key: cfg.get(key) for key in ("preservation_weight", "learning_rate",
            "precision", "strict_numerics", "accumulation_steps", "student_steps", "gradient_steps")},
        "evaluation_configuration": {
            "generation": {key: cfg.get(key) for key in GENERATION_KEYS},
            "scorer": {key: cfg.get(key) for key in SCORER_KEYS}},
        "target_updates": target, "unique_logged_updates": len(records),
        "last_logged_step": max(records, default=0), "saved_checkpoint_step": checkpoint_step,
        "checkpoint_check": "Marker, receipt step and required-file existence only; resume verifies hashes.",
        "duplicate_log_steps": duplicate_steps, "ignored_log_records": invalid_lines,
        "warmup_updates_excluded": warmup_excluded, "recent_timing_observations": len(times),
        "recent_timing_steps": [row["step"] for row in recent],
        "recent_mean_seconds_per_update": mean, "recent_median_seconds_per_update": median,
        "remaining_updates_from_saved_checkpoint": remaining,
        "estimated_full_training_hours": full_hours,
        "estimated_remaining_training_hours": remaining_hours, "warnings": warnings,
    }


def file_digest(path):
    checksum = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            checksum.update(chunk)
    return checksum.hexdigest()


def evaluation_measurement(root, training, benchmark_updates=20):
    """Read sealed, completed evaluations without importing torch or models.

    Input hashes are compared as recorded, not rehashed from remote training
    paths. Output receipts are checked locally. Scientific pairing remains the
    responsibility of the matched evaluation code that produced the receipts.
    """
    root = Path(root)
    errors = []
    status = read_json(root / "status.json", errors)
    contract = read_json(root / "evaluation-contract.json", errors)
    evaluation = read_json(root / "evaluation-report.json", errors)
    receipt = read_json(root / "evaluation-integrity.json", errors)
    if errors or not all((status, contract, evaluation, receipt)):
        raise ValueError("Missing or malformed completed evaluation and integrity receipt")
    if status.get("status") != "complete":
        raise ValueError("Evaluation has not completed")
    seconds = status.get("seconds")
    if type(seconds) not in (int, float) or not math.isfinite(seconds) or seconds <= 0:
        raise ValueError("Evaluation lacks a positive finite measured runtime")
    hashes = receipt.get("sha256", {})
    if not isinstance(hashes, dict):
        raise ValueError("Evaluation integrity receipt has no hash mapping")
    for name in EVALUATION_FILES:
        target = root / name
        if not target.resolve().is_relative_to(root.resolve()) or not target.is_file():
            raise ValueError(f"Evaluation output is missing or escapes its directory: {name}")
        if hashes.get(name) != file_digest(target):
            raise ValueError(f"Evaluation output integrity differs: {name}")
    eval_prompts = training.get("expected_development_prompts", 500)
    for document in (contract, evaluation):
        if document.get("heldout_prompts") != eval_prompts or document.get("samples_per_prompt") != 4:
            raise ValueError(f"Runtime benchmark must evaluate all {eval_prompts} development prompts with four samples each")
    for name in EVALUATION_IDENTITY_KEYS:
        if name not in contract or contract[name] is None:
            raise ValueError(f"Evaluation contract lacks {name}")
    for group, keys in (("generation", GENERATION_KEYS), ("scorer", SCORER_KEYS)):
        actual = contract[group]
        expected = training["evaluation_configuration"][group]
        if not isinstance(actual, dict) or any(key not in actual for key in keys):
            raise ValueError(f"Evaluation contract lacks full {group} settings")
        required = set(keys) - {"student_variant"}
        if any(expected[key] is None for key in required) or any(actual[key] != expected[key] for key in keys):
            raise ValueError(f"Evaluation {group} settings differ from the training configuration")
    source = contract.get("source")
    if not isinstance(source, str) or not Path(source).is_absolute():
        raise ValueError("Evaluation source path is missing or not absolute")
    source_hashes = contract.get("source_sha256", {})
    if not isinstance(source_hashes, dict):
        raise ValueError("Evaluation contract has no source hash mapping")
    shared = {name: source_hashes.get(str(Path(source) / name)) for name in SHARED_SOURCE_FILES}
    if any(not isinstance(value, str) or re.fullmatch(r"[0-9a-f]{64}", value) is None
           for value in shared.values()):
        raise ValueError("Evaluation contract lacks required source file hashes")
    if shared["data/comparisons.jsonl"] != training["configured_comparison_manifest_sha256"]:
        raise ValueError("Evaluation data manifest differs from this training run")
    adapter = contract.get("adapter")
    if not isinstance(adapter, str) or Path(adapter).parent != Path(training["run"]).resolve():
        raise ValueError("Evaluation checkpoint does not belong to the corresponding training run")
    match = re.fullmatch(r"checkpoint-(\d+)", Path(adapter).name)
    if match is None:
        raise ValueError("Evaluation checkpoint name is invalid")
    if int(match.group(1)) != benchmark_updates:
        raise ValueError(f"Evaluation checkpoint does not match the selected {benchmark_updates}-update benchmark")
    directory_match = re.fullmatch(r"checkpoint-(\d+)", root.name)
    if directory_match is not None and int(directory_match.group(1)) != benchmark_updates:
        raise ValueError("Evaluation directory and selected benchmark checkpoint differ")
    rows = [json.loads(line) for line in (root / "evaluation.jsonl").read_text().splitlines() if line.strip()]
    if len(rows) != eval_prompts:
        raise ValueError(f"Evaluation rows do not contain all {eval_prompts} development prompts")
    identities, scores, seen = [], [], set()
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Evaluation contains a non-object record")
        prompt = row.get("prompt_id")
        samples = row.get("samples")
        if (type(prompt) is not int or prompt in seen or not isinstance(samples, list)
                or len(samples) != 4 or any(not isinstance(sample, dict) for sample in samples)):
            raise ValueError("Evaluation rows contain invalid or repeated prompts/sample counts")
        seen.add(prompt)
        seeds = [sample.get("seed") for sample in samples]
        if any(type(seed) is not int for seed in seeds) or len(set(seeds)) != 4:
            raise ValueError("Evaluation seeds are missing or repeated")
        for sample in samples:
            for key in ("original_pickscore", "adapted_pickscore"):
                value = sample.get(key)
                if type(value) not in (int, float) or not math.isfinite(value):
                    raise ValueError("Evaluation contains missing or non-finite PickScores")
        identities.append([prompt, seeds])
        scores.extend(sample["original_pickscore"] for sample in samples)
    return dict(output=str(root), seconds=seconds,
                identity={**{key: contract[key] for key in EVALUATION_IDENTITY_KEYS},
                          "source_sha256": shared, "prompts_and_seeds": identities},
                original_scores=scores)


def evaluation_workflow_measurement(output, training, inner_seconds, timing_root, warnings,
                                    benchmark_updates=20):
    """Use a whole-wrapper timing only when it contains this fresh evaluation.

    Reusing a completed result can finish almost immediately. The saved request
    must select exactly the requested benchmark step, and result completion and sealing must fall
    inside the wrapper's wall-clock interval before its rate can be used.
    """
    if timing_root is None:
        return None
    output = Path(output)
    request = read_json(output.parent / "trajectory-request.json", warnings)
    if (output.name != f"checkpoint-{benchmark_updates:06d}" or not request
            or request.get("steps") != [benchmark_updates]
            or request.get("run") != str(Path(training["run"]).resolve())):
        return None
    root = Path(timing_root) / Path(training["run"]).name
    identity = hashlib.sha256(str(Path(training["run"]).resolve()).encode()).hexdigest()
    method = "diffusion_dpo" if training["experiment_role"] == "diffusion_dpo" else "ot"
    expected_settings = dict(training["settings"], updates=training["target_updates"],
        student_resolution=training["evaluation_configuration"]["generation"]["student_resolution"])
    settings_keys = ("updates", "accumulation_steps", "precision", "strict_numerics",
                     "student_resolution", "student_steps", "gradient_steps")
    fresh = []
    for path in sorted(root.glob("checkpoint-evaluation-*.json")):
        record = read_json(path, warnings)
        if not record or any(record.get(key) != value for key, value in dict(
                schema_version=1, phase="checkpoint-evaluation", scope="checkpoint_evaluation",
                method=method, status="complete", exit_code=0, run_identity=identity,
                comparison_manifest_sha256=training["configured_comparison_manifest_sha256"]).items()):
            continue
        settings = record.get("settings")
        if not isinstance(settings, dict) or any(settings.get(key) != expected_settings[key] for key in settings_keys):
            continue
        try:
            start = datetime.datetime.fromisoformat(record["started_utc"])
            finish = datetime.datetime.fromisoformat(record["finished_utc"])
            if start.tzinfo is None or finish.tzinfo is None or finish <= start:
                raise ValueError("Invalid timezone-aware measurement interval")
            times = [(output / name).stat().st_mtime for name in ("status.json", "evaluation-integrity.json")]
            if not all(start.timestamp() <= timestamp <= finish.timestamp() for timestamp in times):
                warnings.append(f"Ignored {path.name}: saved evaluation was reused or is outside this wrapper interval.")
                continue
            seconds, allocation = record["child_wall_seconds"], record["allocation_seconds"]
            if (any(type(value) not in (int, float) or not math.isfinite(value) or value <= 0
                    for value in (seconds, allocation)) or allocation < seconds or seconds < inner_seconds):
                raise ValueError("Invalid full evaluation duration")
            fresh.append((finish, dict(receipt=str(path), child_wall_seconds=seconds,
                          allocation_seconds=allocation, hardware=record.get("gpu"))))
        except (KeyError, TypeError, ValueError, OSError) as error:
            warnings.append(f"Ignored {path.name}: {error}")
    if len(fresh) > 1:
        warnings.append("Multiple wrapper intervals contain this evaluation; without an explicit output-path binding, full workflow timing is ambiguous and is not used.")
        return None
    return fresh[0][1] if fresh else None


def inspect_evaluation_benchmark(root, training, timing_root=None, benchmark_updates=20):
    result = dict(root=str(root) if root is not None else None,
                  measured_seconds_per_checkpoint=None, completed_evaluations=0,
                  measured_inner_seconds_per_checkpoint=None, timing_scope=None,
                  workflow_receipt=None, hardware=None,
                  benchmark_updates=benchmark_updates, outputs=[], warnings=[])
    if root is None:
        result["warnings"].append("No matched evaluation benchmark supplied; evaluation cost is unknown.")
        return result, None
    root = Path(root)
    direct = (root / "evaluation-contract.json").is_file()
    requested_checkpoint = root / f"checkpoint-{benchmark_updates:06d}"
    candidates = [root] if direct else ([requested_checkpoint] if requested_checkpoint.is_dir() else [])
    if not candidates:
        result["warnings"].append("No completed checkpoint evaluations available yet.")
        return result, None
    try:
        request_path = (root.parent if direct else root) / "trajectory-request.json"
        if request_path.exists() or not direct:
            request = read_json(request_path, result["warnings"])
            if (not request or request.get("steps") != [benchmark_updates]
                    or request.get("run") != str(Path(training["run"]).resolve())):
                raise ValueError(f"Evaluation trajectory request must select step {benchmark_updates} for this training run")
        measured = [evaluation_measurement(path, training, benchmark_updates) for path in candidates]
        first = measured[0]
        for item in measured[1:]:
            if item["identity"] != first["identity"]:
                raise ValueError("Checkpoint evaluation settings, source hashes, prompts or seeds differ")
            if max(abs(a - b) for a, b in zip(item["original_scores"], first["original_scores"])) > 0.001:
                raise ValueError("Original-model scores differ across checkpoint evaluations")
        result.update(measured_seconds_per_checkpoint=statistics.mean(item["seconds"] for item in measured),
                      measured_inner_seconds_per_checkpoint=statistics.mean(item["seconds"] for item in measured),
                      timing_scope="evaluator_inner",
                      completed_evaluations=len(measured), outputs=[item["output"] for item in measured])
        workflow = (evaluation_workflow_measurement(first["output"], training, first["seconds"], timing_root,
                                                  result["warnings"], benchmark_updates) if len(measured) == 1 else None)
        if workflow is not None:
            result.update(measured_seconds_per_checkpoint=workflow["child_wall_seconds"],
                          timing_scope="fresh_checkpoint_workflow", workflow_receipt=workflow["receipt"],
                          measured_workflow_allocation_seconds=workflow["allocation_seconds"],
                          hardware=workflow["hardware"])
            result["warnings"].append("Using a fresh full checkpoint-evaluation wrapper: includes pre-validation, model loading, generation, repeated input hashing and output sealing; excludes the isolated GPU probe and queue delay.")
        else:
            result["warnings"].append("Using inner evaluation timing: model loading and evaluator input rechecks included; subprocess launch and outer pre-validation/sealing excluded. No usable fresh full-workflow timing receipt; confirm GPU in job logs.")
        return result, first
    except (OSError, ValueError, KeyError, TypeError) as error:
        result["warnings"].append(f"Cannot use evaluation benchmark: {error}")
        return result, None


def inspect_workflow_timing(training, timing_root, benchmark_updates=20):
    """Read observed wrapper overhead; never infer checkpoint-write time alone."""
    result = dict(receipt=None, hardware=None, measured_allocation_seconds=None,
                  measured_child_wall_seconds=None, measured_combined_overhead_seconds=None,
                  warnings=[])
    if timing_root is None:
        result["warnings"].append("No workflow timing receipt supplied; setup/checkpoint overhead is unknown.")
        return result
    root = Path(timing_root) / Path(training["run"]).name
    candidates = []
    identity = hashlib.sha256(str(Path(training["run"]).resolve()).encode()).hexdigest()
    for path in sorted(root.glob("training-*.json")):
        receipt = read_json(path, result["warnings"])
        if not receipt or receipt.get("phase") != "benchmark":
            continue
        if receipt.get("status") != "complete" or receipt.get("exit_code") != 0:
            continue
        expected_method = "diffusion_dpo" if training["experiment_role"] == "diffusion_dpo" else "ot"
        expected_scope = "preparation_and_training" if expected_method == "diffusion_dpo" else "training"
        if receipt.get("method") != expected_method or receipt.get("scope") != expected_scope:
            result["warnings"].append(f"Ignored {path.name}: method or measured scope differs.")
            continue
        if (receipt.get("run_identity") != identity
                or receipt.get("comparison_manifest_sha256") != training["configured_comparison_manifest_sha256"]):
            result["warnings"].append(f"Ignored {path.name}: run identity or data manifest differs.")
            continue
        expected = training["settings"]
        settings = receipt.get("settings", {})
        if not isinstance(settings, dict):
            result["warnings"].append(f"Ignored {path.name}: missing settings object.")
            continue
        checked = ("accumulation_steps", "precision", "strict_numerics", "student_steps", "gradient_steps")
        if (any(settings.get(key) != expected.get(key) for key in checked)
                or settings.get("updates") != training["target_updates"]
                or settings.get("student_resolution") != training["evaluation_configuration"]["generation"]["student_resolution"]):
            result["warnings"].append(f"Ignored {path.name}: measured settings differ.")
            continue
        updates = receipt.get("updates", {})
        if (not isinstance(updates, dict) or not positive_integer(updates.get("new_step_count"))
                or updates["new_step_count"] < 5
                or updates.get("timed_step_count") != updates["new_step_count"]):
            result["warnings"].append(f"Ignored {path.name}: fewer than five updates or incomplete update timings.")
            continue
        if updates.get("after_last_step", updates["new_step_count"]) != benchmark_updates:
            result["warnings"].append(f"Ignored {path.name}: training receipt does not end at benchmark step {benchmark_updates}.")
            continue
        values = [receipt.get(key) for key in ("allocation_seconds", "child_wall_seconds", "unaccounted_child_seconds")]
        if any(type(value) not in (int, float) or not math.isfinite(value) or value < 0 for value in values):
            result["warnings"].append(f"Ignored {path.name}: invalid measured durations.")
            continue
        recorded = updates.get("recorded_update_seconds")
        if (type(recorded) not in (int, float) or not math.isfinite(recorded) or recorded <= 0
                or values[0] < values[1] or recorded > values[1]
                or abs(values[2] - (values[1] - recorded)) > 1e-5):
            result["warnings"].append(f"Ignored {path.name}: timing components are inconsistent.")
            continue
        candidates.append((path, receipt))
    if not candidates:
        result["warnings"].append("No usable completed training benchmark wrapper receipt yet.")
        return result
    # Job identifiers in filenames need not sort chronologically; use finish time.
    path, receipt = max(candidates, key=lambda item: item[1].get("finished_utc", ""))
    result.update(receipt=str(path), hardware=receipt.get("gpu"),
                  measured_allocation_seconds=receipt["allocation_seconds"],
                  measured_child_wall_seconds=receipt["child_wall_seconds"],
                  measured_combined_overhead_seconds=receipt["unaccounted_child_seconds"])
    result["warnings"].append("Observed combined overhead includes preparation/loading and benchmark checkpoint I/O; it does not measure each production checkpoint write separately.")
    return result


def scenario_reports(rows, *, matched, evaluations, timing_root=None, train_prompts=5000,
                     benchmark_updates=20, eval_prompts=500):
    """Compare fresh one-pass budgets, not a truncated run on the full bank."""
    measured = [inspect_evaluation_benchmark(path, training, timing_root, benchmark_updates)
                for path, training in zip(evaluations, rows)]
    identity = [item for _, item in measured]
    evals_match = len(identity) == 3 and all(item is not None for item in identity)
    if evals_match:
        first = identity[0]
        evals_match = all(item["identity"] == first["identity"] and max(
            abs(a - b) for a, b in zip(item["original_scores"], first["original_scores"])) <= 0.001
            for item in identity[1:])
    evaluation_rows = [item for item, _ in measured]
    workflow_rows = [inspect_workflow_timing(row, timing_root, benchmark_updates) for row in rows]
    if all(item is not None for item in identity) and not evals_match:
        for item in evaluation_rows:
            item["warnings"].append("The three evaluation benchmarks differ in contract, shared source hashes, prompt/noise identity, or original scores; combined costs are withheld.")
    training_ready = matched and all(row["recent_timing_observations"] >= 5
        and row["last_logged_step"] >= benchmark_updates
        and row["saved_checkpoint_step"] is not None
        and row["saved_checkpoint_step"] >= benchmark_updates for row in rows)
    output = []
    configured_accumulation = [row["settings"].get("accumulation_steps") for row in rows]
    accumulation = configured_accumulation[0] if (configured_accumulation and
        all(positive_integer(value) and value == configured_accumulation[0]
            for value in configured_accumulation)) else (4 if train_prompts == 1000 else 8)
    for prompts in ((train_prompts,) if train_prompts != 5000 else (2500, 5000)):
        updates = math.ceil(prompts / accumulation)
        checkpoints = list(range(200, updates + 1, 200))
        if updates not in checkpoints:
            checkpoints.append(updates)
        arms = []
        for row, evaluation, workflow in zip(rows, evaluation_rows, workflow_rows):
            train_hours = updates * row["recent_mean_seconds_per_update"] / 3600 if training_ready else None
            evaluation_hours = (len(checkpoints) * evaluation["measured_seconds_per_checkpoint"] / 3600
                                if training_ready and evals_match else None)
            automatic_evaluations = 0 if row["experiment_role"] == "diffusion_dpo" else 1
            automatic_hours = (automatic_evaluations * evaluation["measured_seconds_per_checkpoint"] / 3600
                               if training_ready and evals_match else None)
            subtotal = (train_hours + evaluation_hours + automatic_hours
                        if train_hours is not None and evaluation_hours is not None else None)
            resumed_step = row["saved_checkpoint_step"] if prompts == train_prompts else 0
            remaining_hours = (max(0, updates - resumed_step) * row["recent_mean_seconds_per_update"] / 3600
                               if training_ready and resumed_step is not None else None)
            remaining_subtotal = (remaining_hours + evaluation_hours + automatic_hours
                                  if remaining_hours is not None and evaluation_hours is not None else None)
            overhead = workflow["measured_combined_overhead_seconds"]
            overhead_hours = overhead / 3600 if overhead is not None else None
            arms.append(dict(experiment_role=row["experiment_role"], estimated_training_gpu_hours=train_hours,
                             estimated_checkpoint_evaluation_gpu_hours=evaluation_hours,
                             automatic_final_evaluation_count=automatic_evaluations,
                             estimated_automatic_final_evaluation_gpu_hours=automatic_hours,
                             total_evaluation_executions=len(checkpoints) + automatic_evaluations,
                             estimated_training_plus_evaluation_gpu_hours=subtotal,
                             resumed_checkpoint_step=resumed_step,
                             estimated_remaining_training_gpu_hours=remaining_hours,
                             estimated_remaining_training_plus_evaluation_gpu_hours=remaining_subtotal,
                             observed_benchmark_combined_overhead_hours=overhead_hours,
                             estimated_remaining_training_evaluation_and_one_observed_overhead_gpu_hours=(
                                 remaining_subtotal + overhead_hours
                                 if remaining_subtotal is not None and overhead_hours is not None else None),
                             training_startup_hours=None, training_checkpoint_io_hours=None,
                             estimated_entire_experiment_gpu_hours=None))
        training = [arm["estimated_training_gpu_hours"] for arm in arms]
        subtotals = [arm["estimated_training_plus_evaluation_gpu_hours"] for arm in arms]
        remaining_subtotals = [arm["estimated_remaining_training_plus_evaluation_gpu_hours"] for arm in arms]
        with_overhead = [arm["estimated_remaining_training_evaluation_and_one_observed_overhead_gpu_hours"] for arm in arms]
        known_training = bool(arms) and all(value is not None for value in training)
        known_subtotal = bool(arms) and all(value is not None for value in subtotals)
        output.append(dict(training_prompts=prompts, development_prompts=eval_prompts, development_samples_per_prompt=4,
            optimizer_updates=updates, prompts_per_update=accumulation, prompt_visits_with_fixed_accumulation=accumulation * updates,
            extra_prompt_visits_with_fixed_accumulation=accumulation * updates - prompts,
            checkpoint_steps=checkpoints, checkpoint_evaluations_per_arm=len(checkpoints), experiments=arms,
            sequential_training_gpu_hours=sum(training) if known_training else None,
            ideal_parallel_training_wall_hours=max(training) if known_training else None,
            sequential_training_plus_evaluation_gpu_hours=sum(subtotals) if known_subtotal else None,
            ideal_parallel_training_plus_evaluation_wall_hours=max(subtotals) if known_subtotal else None,
            sequential_remaining_training_plus_evaluation_gpu_hours=(sum(remaining_subtotals)
                if arms and all(value is not None for value in remaining_subtotals) else None),
            sequential_remaining_training_evaluation_and_one_observed_overhead_gpu_hours=(sum(with_overhead)
                if arms and all(value is not None for value in with_overhead) else None),
            ideal_parallel_remaining_training_evaluation_and_one_observed_overhead_wall_hours=(max(with_overhead)
                if arms and all(value is not None for value in with_overhead) else None),
            estimated_entire_campaign_gpu_hours=None, queue_wait_hours=None,
            shared_preparation=dict(existing_source_data_and_geometry="Excluded from this marginal training/evaluation budget; preparation time is not inferred from training logs.",
                subset_preparation_gpu_hours=None if prompts == 2500 else 0,
                note=("A true 2500-prompt subset requires a separate matched manifest and training-only geometry; preparation cost is unmeasured. This is a planning projection using 5000-bank timings, not a launch preset."
                      if prompts == 2500 else "Reuses completed frozen data and geometry without recomputation.")),
            caveats=[f"Full training estimates start at zero; remaining estimates resume the published checkpoint only for the measured {train_prompts}-prompt source. A changed subset requires fresh training.",
                "Individual training startup/checkpoint-write costs and queue delay are unmeasured, not zero. Outer evaluation overhead is included only when timing_scope is fresh_checkpoint_workflow; otherwise it remains unknown.",
                f"Checkpoint trajectory evaluates steps {checkpoints}. Existing OT launchers also evaluate their final adapter automatically: one additional full evaluation per OT arm is budgeted; DPO has no such duplicate.",
                f"Already completed step {benchmark_updates} benchmark evaluation is excluded from future cost; its measured runtime is reported separately. Rerunning it would add that cost again.",
                "Adding one observed benchmark overhead is a projection, not a complete job estimate; extra checkpoint writes and restarts can add time.",
                "The automatic final OT evaluation uses the matched evaluation benchmark as a runtime proxy; its wrapper overhead can differ.",
                "Parallel wall time is an ideal lower bound requiring three GPUs at the measured speeds without contention."] + ([
                "2500 prompts at eight per update means 313 updates and 2504 prompt visits with the current fixed accumulation; an exact single pass needs a partial final update.",
                "Running 313 updates on the 5000-prompt dataset is not the 2500-prompt experiment; both arms and DPO need the same frozen subset, and subset image-count mix can change throughput."] if prompts == 2500 else [])))
    hardware_names = [workflow["hardware"].get("name") if isinstance(workflow["hardware"], dict) else None
                      for workflow in workflow_rows]
    evaluation_hardware_names = [evaluation["hardware"].get("name") if isinstance(evaluation["hardware"], dict) else None
                                 for evaluation in evaluation_rows]
    hardware_known = bool(hardware_names) and all(isinstance(name, str) and name for name in hardware_names)
    return dict(benchmark_updates=benchmark_updates, development_prompts=eval_prompts,
                evaluation_benchmarks=evaluation_rows, training_workflow_timings=workflow_rows,
                benchmark_hardware_summary=dict(training_gpu_names=hardware_names,
                    evaluation_gpu_names=evaluation_hardware_names,
                    all_training_gpu_models_recorded=bool(hardware_known),
                    all_training_gpu_models_same=bool(hardware_known and len(set(hardware_names)) == 1),
                    note="Rates apply only at the actual measured hardware speed. Unknown GPU metadata does not establish H200 execution; evaluation GPU identity must also be checked in its job log."),
                matched_evaluation_benchmarks=evals_match,
                training_benchmarks_ready=bool(training_ready), scenarios=output)


def report(runs, *, window=20, warmup=2, evaluation_benchmarks=None, timing_root=None, train_prompts=5000,
           benchmark_updates=20, eval_prompts=500):
    if type(train_prompts) is not int or train_prompts not in (1000, 2000, 5000):
        raise ValueError("train_prompts must be 1000, 2000 or 5000")
    if type(benchmark_updates) is not int or benchmark_updates not in (10, 20):
        raise ValueError("benchmark_updates must be 10 or 20")
    if type(eval_prompts) is not int or eval_prompts not in (200, 250, 500):
        raise ValueError("eval_prompts must be 200, 250 or 500")
    if eval_prompts != 500 and train_prompts != 1000:
        raise ValueError(f"The {eval_prompts}-development-prompt profile requires 1000 training prompts")
    if not positive_integer(window) or type(warmup) is not int or warmup < 0:
        raise ValueError("window must be positive and warmup must be nonnegative")
    runs = list(runs)
    if evaluation_benchmarks is not None and len(evaluation_benchmarks) != len(runs):
        raise ValueError("Supply one --evaluation-benchmarks directory per run, in the same order")
    rows = [inspect_run(path, window=window, warmup=warmup, train_prompts=train_prompts,
                        eval_prompts=eval_prompts) for path in runs]
    remaining = [row["estimated_remaining_training_hours"] for row in rows]
    all_estimable = bool(rows) and all(value is not None for value in remaining)
    manifests = [row["configured_comparison_manifest_sha256"] for row in rows]
    same_manifest = bool(manifests) and all(isinstance(value, str) and value and value == manifests[0]
                                          for value in manifests)
    matched = len(rows) == 3 and sorted(row["experiment_role"] for row in rows) == [
        "diffusion_dpo", "ot_preservation_0.005", "ot_preservation_0.01"] and same_manifest and all(
        row["matches_planned_settings"] for row in rows)
    ready = all_estimable and matched
    scenarios = scenario_reports(rows, matched=matched,
                                 evaluations=evaluation_benchmarks or [None] * len(rows), timing_root=timing_root,
                                 train_prompts=train_prompts, benchmark_updates=benchmark_updates,
                                 eval_prompts=eval_prompts)
    return {"runs": rows, **scenarios, "summary": {
        "all_runs_have_estimates": all_estimable,
        "three_planned_configurations_match": bool(matched),
        "sequential_remaining_gpu_hours": sum(remaining) if ready else None,
        "ideal_parallel_remaining_wall_hours": max(remaining) if ready else None,
        "aggregate_note": "Totals require all three measured runs with the planned minimum-14 settings and the same configured data-manifest hash. This report does not verify artifact hashes.",
        "assumptions": "Recent arithmetic mean update time continues; parallel estimate requires one GPU per run at the measured speed, without contention.",
        "excludes": EXCLUSIONS,
        "limitations": "These are extrapolations, not confidence intervals. Prompt image counts, hardware and warmup can change throughput. An unknown GPU is not evidence of H200 execution.",
    }}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, default=Path("output"))
    parser.add_argument("--train-prompts", type=int, choices=(1000, 2000, 5000), default=5000)
    parser.add_argument("--eval-prompts", type=int, choices=(200, 250, 500), default=500,
                        help="Expected shared development prompt count (default: 500).")
    parser.add_argument("--benchmark-updates", type=int, choices=(10, 20), default=20,
                        help="Selected benchmark checkpoint boundary (default: 20).")
    parser.add_argument("--tag", help="Run suffix; defaults to the selected development profile. Use --tag=-256 for a leading hyphen.")
    parser.add_argument("--runs", type=Path, nargs="+", help="Explicit run directories instead of the three default experiment paths.")
    parser.add_argument("--evaluation-benchmarks", type=Path, nargs="+",
                        help="One sealed matched evaluation or trajectory directory per run, in the same order; must use the selected development count and four samples each.")
    parser.add_argument("--timing-root", type=Path,
                        help="Wrapper timing receipts root (default: OUTPUT_ROOT/experiment-timings).")
    parser.add_argument("--window", type=int, default=20, help="Maximum recent valid update timings per run (default: 20).")
    parser.add_argument("--warmup", type=int, default=2, help="Initial successful updates to omit when at least three timings remain (default: 2).")
    args = parser.parse_args()
    prefix = {1000: "public1k64", 2000: "public2k64", 5000: "public5k64"}[args.train_prompts]
    tag = args.tag if args.tag is not None else '-256-min14' + (f'-dev{args.eval_prompts}' if args.eval_prompts != 500 else '')
    runs = args.runs or [args.output_root / f"{prefix}-{name}{tag}-fp32" for name in (
        "pres1e-2", "pres5e-3", "dpo-cover-beta5000-lr1e-5")]
    try:
        result = report(runs, window=args.window, warmup=args.warmup, evaluation_benchmarks=args.evaluation_benchmarks,
                        timing_root=args.timing_root or args.output_root / "experiment-timings",
                        train_prompts=args.train_prompts, benchmark_updates=args.benchmark_updates,
                        eval_prompts=args.eval_prompts)
    except ValueError as error:
        parser.error(str(error))
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
