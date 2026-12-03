#!/usr/bin/env python3
"""Watch one verified Slurm geometry job and cancel after saved anchor progress.

Run this CPU-only observer inside a separate batch job. It never edits geometry
or removes cache files. A logged prompt is printed only after its cache is saved.
"""
import argparse
import getpass
import json
from pathlib import Path
import re
import subprocess
import time


TERMINAL = {"COMPLETED", "CANCELLED", "FAILED", "TIMEOUT", "NODE_FAIL", "OUT_OF_MEMORY", "PREEMPTED", "BOOT_FAIL"}


def field(record, name):
    match = re.search(r"(?:^|\s)" + re.escape(name) + r"=(.*?)(?=\s+[A-Za-z][A-Za-z0-9_:]*=|$)", record)
    return match.group(1).strip() if match else None


def verify_job(record, job_id, repo, user):
    """Fail closed if a numeric ID refers to another command, owner or log."""
    repo = Path(repo).resolve()
    expected = dict(JobId=str(job_id), JobName="public5k64-geometry", WorkDir=str(repo),
                    Command=str(repo / "cluster/public5k64_gpu.sbatch"))
    for key, value in expected.items():
        if field(record, key) != value:
            raise ValueError(f"Refusing cancellation: target {key} differs from the expected geometry job")
    if not (field(record, "UserId") or "").startswith(user + "("):
        raise ValueError("Refusing cancellation: target job belongs to another user")
    log = field(record, "StdOut")
    if log is None or Path(log).resolve() != repo / "logs" / f"public5k64-geometry-{job_id}.out":
        raise ValueError("Refusing cancellation: target has an unexpected output log")
    return Path(log), field(record, "JobState")


def latest_progress(log):
    if not log.is_file():
        return None
    # Only complete recent lines; never load an unbounded model log into memory.
    with log.open("rb") as stream:
        stream.seek(0, 2)
        size = stream.tell()
        start = max(0, size - 262144)
        stream.seek(start)
        data = stream.read()
    lines = data.split(b"\n")
    if start:
        lines = lines[1:]
    lines = lines[:-1]  # A trailing partial line does not establish saved progress.
    for line in reversed(lines):
        if not line.startswith(b"ORIGINAL_ANCHORS {"):
            continue
        row = json.loads(line.split(b" ", 1)[1])
        done, total = row.get("completed_prompts"), row.get("total_prompts")
        if type(done) is not int or type(total) is not int or total != 5500 or not 0 <= done <= total:
            raise ValueError("Unexpected anchor progress: expected the original 5,000 + 500 geometry job")
        return row
    return None


def observe_once(job_id, threshold, repo, *, user=None, runner=subprocess.run):
    query = runner(["scontrol", "show", "job", "-o", str(job_id)], capture_output=True, text=True)
    if query.returncode:
        error = (query.stderr or "").strip()
        if "Invalid job id" in error:
            return dict(status="job_no_longer_available", job_id=job_id, cancellation_requested=False)
        raise RuntimeError(f"Cannot verify target job; no cancellation attempted: {error}")
    log, state = verify_job(query.stdout.strip(), job_id, repo, user or getpass.getuser())
    if state in TERMINAL:
        return dict(status="target_finished", job_id=job_id, job_state=state, cancellation_requested=False)
    row = latest_progress(log)
    done = row["completed_prompts"] if row else None
    if done is not None and done >= threshold:
        # Re-check the same numeric target immediately before the one allowed mutation.
        verify = runner(["scontrol", "show", "job", "-o", str(job_id)], capture_output=True, text=True)
        if verify.returncode:
            raise RuntimeError("Target could not be reverified; no cancellation attempted")
        _, fresh_state = verify_job(verify.stdout.strip(), job_id, repo, user or getpass.getuser())
        if fresh_state in TERMINAL:
            return dict(status="target_finished", job_id=job_id, job_state=fresh_state, cancellation_requested=False)
        cancel = runner(["scancel", str(job_id)], capture_output=True, text=True)
        if cancel.returncode:
            raise RuntimeError(f"scancel did not confirm cancellation request: {cancel.stderr}")
        return dict(status="cancellation_requested", job_id=job_id, completed_prompts=done,
                    cancellation_requested=True,
                    note="Wait until the target job leaves squeue before preparing the new subset.")
    return dict(status="waiting", job_id=job_id, job_state=state, completed_prompts=done,
                threshold=threshold, cancellation_requested=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--job-id", type=int, required=True)
    parser.add_argument("--threshold", type=int, default=2000, choices=(1000, 2000))
    parser.add_argument("--repo", type=Path, default=Path.cwd())
    parser.add_argument("--poll-seconds", type=int, default=30)
    args = parser.parse_args()
    if args.job_id <= 0 or not 5 <= args.poll_seconds <= 300:
        parser.error("job-id must be positive; poll-seconds must be between 5 and 300")
    previous = None
    while True:
        result = observe_once(args.job_id, args.threshold, args.repo)
        if result != previous:
            print(json.dumps(result), flush=True)
            previous = result
        if result["status"] != "waiting":
            return
        time.sleep(args.poll_seconds)


if __name__ == "__main__":
    main()
