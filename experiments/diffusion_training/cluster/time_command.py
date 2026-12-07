#!/usr/bin/env python3
"""Time an existing command without changing its scientific settings.

Receipts live outside experiment directories, contain no command arguments or
personal paths, and never replace a previous invocation's receipt. A complete
receipt means the child exited successfully, not that training reached its full
configured update budget.
"""
from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time


SETTING_KEYS = ("updates", "accumulation_steps", "precision", "strict_numerics",
                "student_resolution", "student_steps", "gradient_steps", "checkpoint_every")
GPU_PROBE = """
import json
import torch
if not torch.cuda.is_available():
    raise RuntimeError('No visible CUDA device')
p = torch.cuda.get_device_properties(0)
print(json.dumps(dict(name=torch.cuda.get_device_name(0),
    visible_device_count=torch.cuda.device_count(), memory_gib=p.total_memory / 2**30,
    torch_version=torch.__version__, cuda_version=torch.version.cuda)))
"""


def utc_now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def probe_gpu(python):
    """Query CUDA-visible device zero in a separate interpreter, not nvidia-smi."""
    try:
        result = subprocess.run([str(python), "-c", GPU_PROBE], text=True,
                                capture_output=True, timeout=45, check=True)
        value = json.loads(result.stdout.strip().splitlines()[-1])
        if (not isinstance(value, dict) or not isinstance(value.get("name"), str)
                or type(value.get("visible_device_count")) is not int
                or value["visible_device_count"] < 1
                or type(value.get("memory_gib")) not in (int, float)
                or not math.isfinite(value["memory_gib"]) or value["memory_gib"] <= 0):
            raise ValueError("Invalid GPU metadata")
        return {key: value.get(key) for key in (
            "name", "visible_device_count", "memory_gib", "torch_version", "cuda_version")}, []
    except (OSError, ValueError, IndexError, subprocess.SubprocessError):
        # Do not copy stderr: import and scheduler messages may contain paths.
        return None, ["CUDA-visible GPU probe failed; this receipt does not establish GPU hardware."]


def read_updates(root):
    records, invalid = {}, 0
    path = Path(root) / "train.jsonl"
    if not path.is_file():
        return records, invalid
    with path.open() as stream:
        for line in stream:
            if not line.strip():
                continue
            try:
                row = json.loads(line)
                if not isinstance(row, dict) or type(row.get("step")) is not int or row["step"] < 1:
                    raise ValueError("Invalid step")
                records[row["step"]] = row
            except ValueError:
                invalid += 1
    return records, invalid


def settings_identity(root):
    root = Path(root)
    for name in ("dpo-config.json", "train-config.json", "resolved-config.json"):
        path = root / name
        if not path.is_file():
            continue
        try:
            cfg = json.loads(path.read_text())
            if name == "dpo-config.json":
                cfg = cfg.get("config", {})
            if not isinstance(cfg, dict):
                continue
            settings = {key: cfg.get(key) for key in SETTING_KEYS
                        if isinstance(cfg.get(key), (int, float, str, bool))}
            manifest = cfg.get("comparison_manifest_sha256")
            if not isinstance(manifest, str) or len(manifest) != 64 or any(
                    c not in "0123456789abcdef" for c in manifest):
                manifest = None
            return settings, manifest
        except (OSError, ValueError, AttributeError):
            continue
    return {}, None


def write_owned_receipt(path, record):
    """Replace only the receipt reserved exclusively by this invocation."""
    descriptor, temporary = tempfile.mkstemp(prefix=".timing-", suffix=".json", dir=path.parent)
    try:
        with os.fdopen(descriptor, "w") as stream:
            json.dump(record, stream, indent=2, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def run_command(*, receipt, run, phase, method, scope, python, command):
    receipt, root = Path(receipt).resolve(), Path(run).resolve()
    if receipt.is_relative_to(root) or root.is_relative_to(receipt.parent):
        raise ValueError("Timing receipt must be outside and separate from the training directory")
    if not command:
        raise ValueError("An explicit child command is required")
    receipt.parent.mkdir(parents=True, exist_ok=True)
    # Reserve before probing or executing. A duplicate job must not run twice.
    descriptor = os.open(receipt, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    started, started_utc = time.monotonic(), utc_now()
    record = dict(schema_version=1, status="running", phase=phase, method=method, scope=scope,
                  run_identity=hashlib.sha256(str(root).encode()).hexdigest(),
                  started_utc=started_utc, warnings=[],
                  measurement_note="Wrapper wall time inside an allocation; excludes queue delay and any work before this wrapper. Unaccounted time combines setup, validation, checkpoint I/O and other child work, not an individual stage estimate.")
    with os.fdopen(descriptor, "w") as stream:
        json.dump(record, stream, indent=2)
        stream.write("\n")
    before, invalid_before = read_updates(root)
    probe_started = time.monotonic()
    gpu, warnings = probe_gpu(python)
    record.update(gpu=gpu, hardware_probe_seconds=time.monotonic() - probe_started)
    record["warnings"].extend(warnings)
    child_started = time.monotonic()
    try:
        # Inherited streams preserve the original Slurm log and error messages.
        exit_code = subprocess.run(command, check=False).returncode
    except OSError:
        exit_code = 127
        record["warnings"].append("Child process could not start.")
    except KeyboardInterrupt:
        exit_code = 130
        record["warnings"].append("Timing wrapper interrupted.")
    child_seconds = time.monotonic() - child_started
    after, invalid_after = read_updates(root)
    changed = [row for step, row in after.items() if row != before.get(step)]
    if scope == "checkpoint_evaluation" and changed:
        record["warnings"].append("Training advanced concurrently. Its updates are excluded from evaluation time accounting.")
        changed = []
    timings = [row["step_seconds"] for row in changed
               if type(row.get("step_seconds")) in (int, float)
               and math.isfinite(row["step_seconds"]) and row["step_seconds"] > 0]
    recorded_seconds = sum(timings)
    settings, manifest = settings_identity(root)
    if invalid_before or invalid_after:
        record["warnings"].append("Malformed or partially written training-log rows were excluded.")
    if len(timings) != len(changed):
        record["warnings"].append("Some changed training rows lack valid update timings.")
    if recorded_seconds > child_seconds:
        record["warnings"].append("Logged update time exceeds child wall time; do not infer overhead from this receipt.")
    record.update(status="complete" if exit_code == 0 else "failed", exit_code=exit_code,
                  finished_utc=utc_now(), allocation_seconds=time.monotonic() - started,
                  child_wall_seconds=child_seconds, settings=settings,
                  comparison_manifest_sha256=manifest,
                  updates=dict(before_last_step=max(before, default=0), after_last_step=max(after, default=0),
                               new_step_count=len(changed), timed_step_count=len(timings),
                               recorded_update_seconds=recorded_seconds),
                  unaccounted_child_seconds=max(0.0, child_seconds - recorded_seconds))
    write_owned_receipt(receipt, record)
    print("TIMING " + json.dumps({key: record[key] for key in (
        "status", "phase", "method", "exit_code", "allocation_seconds", "child_wall_seconds", "gpu")}), flush=True)
    # Preserve the conventional shell code for children terminated by a signal.
    return exit_code if exit_code >= 0 else 128 - exit_code


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--receipt", type=Path, required=True)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--phase", choices=("benchmark", "train", "checkpoint-evaluation"), required=True)
    parser.add_argument("--method", choices=("ot", "diffusion_dpo"), required=True)
    parser.add_argument("--scope", choices=("training", "training_and_final_evaluation",
                        "preparation_and_training", "checkpoint_evaluation"), default="training")
    parser.add_argument("--python", type=Path, default=Path(sys.executable), help="Training interpreter used for isolated CUDA metadata probe")
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    command = args.command[1:] if args.command[:1] == ["--"] else args.command
    try:
        return run_command(receipt=args.receipt, run=args.run, phase=args.phase, method=args.method,
                           scope=args.scope, python=args.python, command=command)
    except (OSError, ValueError) as error:
        parser.exit(2, f"Timing wrapper failed ({type(error).__name__}); child success is not established.\n")


if __name__ == "__main__":
    raise SystemExit(main())
