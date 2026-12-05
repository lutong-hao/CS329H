#!/usr/bin/env python3
"""Export selected saved metrics to W&B without importing training dependencies.

Dry-run is the default. --upload explicitly enables network writes. The optional
follower runs separately from training, so logging failures cannot stop a GPU job.
"""
from contextlib import ExitStack, contextmanager
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import sys
import time
from urllib.parse import unquote, urlsplit

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from distillation.wandb_payloads import collect_payload

SDK_VERSION = "0.31.2"
API_URL = "https://api.forge.coreweave.com"
PRIVACY_SETTINGS = dict(
    base_url=API_URL, console="off", save_code=False, disable_code=True,
    disable_git=True, disable_job_creation=True, x_disable_meta=True,
    x_disable_machine_info=True, x_disable_stats=True, x_save_requirements=False,
    host="metrics-exporter", program="metrics-uploader", capture_loggers={}, label_disable=True,
    x_executable="python", username="", email="", git_remote_url="", git_commit="",
    symlink=False, init_timeout=45,
)
TERMINAL = {"complete", "benchmark_complete", "failed", "ready_for_training"}


def destination(url):
    """Accept the actual project link; never treat its UI host as an API host."""
    parsed = urlsplit(url)
    if parsed.scheme != "https" or parsed.username or parsed.password or parsed.query or parsed.fragment:
        raise ValueError("Use the HTTPS project URL without credentials, query or fragment.")
    parts = parsed.path.strip("/").split("/")
    if parsed.netloc == "forge.coreweave.com" and parts[:1] == ["wandb"]:
        parts = parts[1:]
    elif parsed.netloc != "wandb.ai":
        raise ValueError("Expected a forge.coreweave.com/wandb or wandb.ai project URL.")
    if len(parts) != 2:
        raise ValueError("Expected the project link, ending in ENTITY/PROJECT.")
    entity, project = map(unquote, parts)
    if not re.fullmatch(r"[A-Za-z0-9_.-]+", entity):
        raise ValueError("Invalid project entity.")
    if not project.strip() or len(project) > 128 or any(c in project for c in "/\\#?%:") or any(ord(c) < 32 for c in project):
        raise ValueError("Invalid project name.")
    return entity, project


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def export_id(root, entity, project, revision="v1"):
    # The local path distinguishes experiments but is never uploaded in plaintext.
    return digest(["metrics-export-v1", str(Path(root).resolve()), entity, project, revision])[:24]


def source_status(root):
    try:
        value = json.loads((root / "status.json").read_text())
        return value.get("status") if isinstance(value, dict) else None
    except (OSError, ValueError):
        return None


def run_name(config, run_id):
    method = config.get("method", "unknown")
    if method == "ot":
        label = f"OT-pres{config.get('preservation_weight', 'unknown')}"
    elif method == "diffusion_dpo":
        label = f"DPO-beta{config.get('beta', 'unknown')}"
    else:
        label = method
    return f"{label}-{run_id[:6]}"


def read_state(path):
    if not path.exists():
        return None
    value = json.loads(path.read_text())
    if not isinstance(value, dict) or value.get("schema_version") != 1:
        raise ValueError("Unrecognized local export state; use a new --revision.")
    return value


def atomic_json(path, value):
    pending = path.with_suffix(".tmp")
    pending.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    pending.replace(path)


@contextmanager
def export_lock(path):
    import fcntl
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise ValueError("Another uploader is already exporting this experiment.") from exc
        try:
            yield
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)


class ExportSession:
    def __init__(self, root, entity, project, state_root, revision, sdk):
        self.root = Path(root).resolve()
        self.entity, self.project = entity, project
        self.id = export_id(self.root, entity, project, revision)
        self.directory = Path(state_root) / self.id
        self.directory.mkdir(parents=True, exist_ok=True)
        self.state_path = self.directory / "export-state.json"
        self.state = read_state(self.state_path)
        self.sdk = sdk
        self.run = None
        self.cursor = 0
        self.logged = 0
        self.config_hash = None
        self.last_progress = None

    def validate(self, payload):
        config_hash = digest(payload["config"])
        if self.config_hash is not None and config_hash != self.config_hash:
            raise ValueError("Saved configuration changed during export; use a new --revision.")
        if self.state and self.state.get("config_sha256") != config_hash:
            raise ValueError("Saved configuration differs from the previous export; use a new --revision.")
        current = {str(row["step"]): digest(row["metrics"]) for row in payload["history"]}
        previous = self.state.get("history_sha256", {}) if self.state else {}
        if any(current.get(step) != checksum for step, checksum in previous.items()):
            raise ValueError("Previously exported training history changed or was truncated; use a new --revision.")
        return config_hash, current

    def push(self, payload):
        config_hash, history_hashes = self.validate(payload)
        if self.run is None:
            sdk_directory = self.directory / "sdk"
            sdk_directory.mkdir(exist_ok=True)
            self.run = self.sdk.init(
                entity=self.entity, project=self.project, id=self.id,
                name=run_name(payload["config"], self.id), config=payload["config"],
                job_type="saved-metrics-export", mode="online",
                resume="allow" if self.state is not None else "never",
                reinit="create_new", dir=str(sdk_directory),
                settings=self.sdk.Settings(**PRIVACY_SETTINGS),
            )
            if self.run is None:
                raise ValueError("W&B did not start a logging run.")
            if self.state is None and self.run.resumed:
                raise ValueError("Remote run exists without a local source receipt; use a new --revision.")
            self.config_hash = config_hash
            self.cursor = int(self.run.step)
            self.run.define_metric("optimizer_step")
            self.run.define_metric("train/*", step_metric="optimizer_step")
        state = dict(schema_version=1, config_sha256=config_hash,
                     history_sha256=history_hashes)
        # Record the intended values before asynchronous SDK submissions. This
        # detects altered source history even if delivery finishes after a crash.
        # Only the server-reported step is authoritative about delivery itself.
        atomic_json(self.state_path, state)
        self.state = state
        for row in payload["history"]:
            if row["step"] < self.cursor:
                continue
            # Explicit steps otherwise buffer the newest completed update until
            # another step or finish, leaving a long-running follower one behind.
            self.run.log(dict(row["metrics"], optimizer_step=row["step"]),
                         step=row["step"], commit=True)
            self.cursor = row["step"] + 1
            self.logged += 1
        status = source_status(self.root)
        self.run.summary.update(dict(payload["summary"], **{
            "export/source_training_complete": status == "complete",
            "export/source_benchmark_complete": status == "benchmark_complete",
            "export/source_failed": status == "failed",
        }))
        progress = (self.logged, self.cursor, status in TERMINAL)
        if progress != self.last_progress:
            print("EXPORT_PROGRESS " + json.dumps({"id": self.id, "new_history_rows": self.logged,
                  "next_history_step": self.cursor, "source_stage_finished": status in TERMINAL}), flush=True)
            self.last_progress = progress

    def finish(self, exit_code=0):
        if self.run is not None:
            self.run.finish(exit_code=exit_code)


def load_sdk():
    # Keep SDK errors/console/code outside remote diagnostics as well. This
    # process is separate from training; these settings cannot change its RNG.
    os.environ.update(WANDB_ERROR_REPORTING="false", WANDB_DISABLE_CODE="true",
                      WANDB_SAVE_CODE="false", WANDB_DISABLE_GIT="true",
                      WANDB_CONSOLE="off")
    try:
        import wandb
    except ImportError as exc:
        raise ValueError("Install cluster/requirements-wandb.txt in the separate .wandb-venv first.") from exc
    if wandb.__version__ != SDK_VERSION:
        raise ValueError(f"Use the tested wandb=={SDK_VERSION} from cluster/requirements-wandb.txt.")
    return wandb


def export_runs(roots, entity, project, state_root, *, revision="v1", follow=False,
                poll_seconds=30, max_seconds=3600, sdk=None):
    roots = [Path(root).resolve() for root in roots]
    state_root = Path(state_root).resolve()
    destinations = [state_root] + [(state_root / export_id(root, entity, project, revision)).resolve()
                                 for root in roots]
    if any(source.is_relative_to(dest) or dest.is_relative_to(source)
           for source in roots for dest in destinations):
        raise ValueError("Export state and scientific source directories must not overlap.")
    for directory in destinations[1:]:
        if directory.exists() and any(path.is_symlink() for path in directory.rglob("*")):
            raise ValueError("Managed export directories must not contain symlinked write targets.")
    sdk = sdk or load_sdk()
    started = time.monotonic()
    sessions = []
    failed = True
    with ExitStack() as locks:
        for root in roots:
            run_id = export_id(root, entity, project, revision)
            locks.enter_context(export_lock(Path(state_root) / run_id / "export.lock"))
            sessions.append(ExportSession(root, entity, project, state_root, revision, sdk))
        try:
            while True:
                for session in sessions:
                    payload = collect_payload(session.root)
                    if payload["config"].get("method", "unknown") == "unknown":
                        if not follow:
                            raise ValueError("No recognizable saved experiment configuration; check --runs.")
                        continue
                    session.push(payload)
                if not follow or all(source_status(s.root) in TERMINAL for s in sessions):
                    break
                remaining = max_seconds - (time.monotonic() - started)
                if remaining <= 0:
                    break
                time.sleep(min(poll_seconds, remaining))
            failed = False
        finally:
            finish_errors = []
            for session in sessions:
                try:
                    session.finish(exit_code=1 if failed else 0)
                except Exception as error:
                    finish_errors.append(error)
            if finish_errors and not failed:
                raise ValueError("W&B could not confirm upload completion; retry using the same export state.") from finish_errors[0]
    return {"exports": [{"id": session.id, "new_history_rows": session.logged,
                          "started": session.run is not None} for session in sessions],
            "note": "Uploader completion is separate from training completion. Inspect export/source_* summary fields."}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-url", default=os.environ.get("WANDB_PROJECT_URL"))
    parser.add_argument("--runs", type=Path, nargs="+", required=True)
    parser.add_argument("--upload", action="store_true", help="Send selected metrics to the specified project; otherwise only print the payload.")
    parser.add_argument("--follow", action="store_true", help="Poll saved files until source jobs finish or --max-seconds expires.")
    parser.add_argument("--poll-seconds", type=float, default=30)
    parser.add_argument("--max-seconds", type=float, default=3600)
    parser.add_argument("--revision", default="v1", help="Choose a new name only to intentionally create a separate export, for changed history or recovery without a resume receipt.")
    parser.add_argument("--state-root", type=Path, default=Path("output/wandb-exports"))
    args = parser.parse_args(argv)
    try:
        if not args.project_url:
            raise ValueError("Provide --project-url or export WANDB_PROJECT_URL.")
        entity, project = destination(args.project_url)
        if not re.fullmatch(r"[A-Za-z0-9_-]{1,32}", args.revision):
            raise ValueError("revision must contain 1..32 letters, digits, underscores or hyphens.")
        if not 1 <= args.poll_seconds <= 3600 or not 1 <= args.max_seconds <= 604800:
            raise ValueError("poll-seconds must be 1..3600 and max-seconds 1..604800.")
        roots = [root.resolve() for root in args.runs]
        if len(set(roots)) != len(roots):
            raise ValueError("Specify each experiment only once.")
        if not args.upload:
            if args.follow:
                raise ValueError("--follow requires --upload; omit both for a dry-run.")
            result = {"destination": {"entity": entity, "project": project}, "network_writes": False,
                      "runs": [dict(id=export_id(root, entity, project, args.revision),
                                    **collect_payload(root)) for root in roots]}
        else:
            result = export_runs(roots, entity, project, args.state_root,
                                 revision=args.revision, follow=args.follow,
                                 poll_seconds=args.poll_seconds, max_seconds=args.max_seconds)
        print(json.dumps(result, indent=2, allow_nan=False))
    except (OSError, ValueError) as error:
        parser.exit(1, f"Metrics export stopped: {error}\n")


if __name__ == "__main__":
    main()
