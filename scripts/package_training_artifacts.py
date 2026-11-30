"""Package compact local evidence without changing original run directories.

Requires matplotlib for derived charts. Run from this repository with:
  python scripts/package_training_artifacts.py --project-root /path/to/project
Large model/data files are inventoried, never copied. Missing records stay missing.
"""
from __future__ import annotations

import argparse
import csv
import fnmatch
import hashlib
import json
from pathlib import Path
import shutil

try:
    from .artifact_privacy import sanitize_bundle
except ImportError:
    from artifact_privacy import sanitize_bundle

RUNS = ("generated-smoke", "generated-pilot", "generated-pilot-lr1e-5",
        "generated-pilot-lr1e-5-pres1e-2", "generated-pilot-lr1e-5-pres1e-2-u1000")
CATEGORIES = {
    "summary_markdown": ["summary.md"], "summary_json": ["summary.json"],
    "metrics_png": ["metrics.png"], "metrics_pdf": ["metrics.pdf"],
    "geometry_report": ["geometry-report.json"], "geometry_tensor": ["geometry.pt"],
    "comparison_features_tensor": ["comparison-features.pt"],
    "training_jsonl": ["train.jsonl"], "training_csv": ["training.csv"],
    "evaluation_jsonl": ["evaluation.jsonl", "pair-scores.jsonl"],
    "evaluation_report": ["evaluation-report.json", "report.json"],
    "checkpoints": ["checkpoint*", "*.safetensors"], "previews": ["preview/*"],
    "data": ["data/*", "train-prompts.jsonl", "heldout-prompts.jsonl"],
    "resolved_config": ["resolved-config.json", "resolved_config.json"],
    "actual_training_config": ["train-config.json", "sft_run.json"],
    "environment": ["environment*", "*freeze*"], "status": ["status.json"],
    "stages": ["stages.json", "stages.jsonl", "stage*.json", "stages/*"],
    "logs": ["*.log", "*.out", "*.err", "logs/*"], "diagnostics": ["diagnostics/*"],
}
LARGE_SUFFIXES = {".pt", ".pth", ".safetensors", ".npy", ".npz", ".bin", ".tar", ".tgz"}
SMALL_SUFFIXES = {".json", ".jsonl", ".csv", ".md", ".txt", ".log", ".out", ".err", ".png", ".pdf"}


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def read_json(path):
    return json.loads(path.read_text()) if path.is_file() else None


def package(source, destination, kind, max_bytes):
    destination.mkdir(parents=True, exist_ok=True)
    files, excluded = [], []
    log_number = 0
    for path in sorted(source.rglob("*")) if source.is_dir() else []:
        if not path.is_file():
            continue
        relative = path.relative_to(source)
        size = path.stat().st_size
        if path.is_symlink():
            excluded.append({"path": str(relative), "source": str(path), "reason": "symlink not followed"})
            continue
        large = path.suffix.lower() in LARGE_SUFFIXES or size > max_bytes
        image_data = (path.suffix.lower() == ".png" and kind == "run"
                      and len(relative.parts) > 1
                      and "preview" not in relative.parts and "diagnostics" not in relative.parts)
        code = path.suffix.lower() == ".py"
        if large or image_data or code or path.suffix.lower() not in SMALL_SUFFIXES:
            excluded.append({"path": str(relative), "source": str(path), "bytes": size,
                             "reason": "large/model/data artifact" if large or image_data else "not a compact report (source code retained in original location)",
                             "sha256": sha(path) if size <= max_bytes else None})
            continue
        if kind == "scheduler-logs":
            log_number += 1
            public_relative = Path(f"log-{log_number:03d}{path.suffix.lower()}")
        else:
            public_relative = relative
        target = destination / public_relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, target)
        digest = sha(path)
        assert sha(target) == digest
        files.append({"path": str(public_relative), "kind": "original", "source": str(path),
                      "sha256": digest, "bytes": size})

    def derived(name, inputs, method):
        target = destination / name
        files.append({"path": name, "kind": "derived", "sha256": sha(target),
                      "bytes": target.stat().st_size, "method": method,
                      "inputs": [{"source": str(p), "sha256": sha(p)} for p in inputs]})

    summary = read_json(source / "summary.json")
    if summary is not None:
        for key, name in (("geometry", "geometry-report.json"), ("evaluation", "evaluation-report.json")):
            if key in summary and not (source / name).exists():
                write_json(destination / name, {"artifact_kind": "derived", "source": "summary.json",
                                               "source_field": key, "report": summary[key]})
                derived(name, [source / "summary.json"], f"Exact extraction of summary.json.{key}; not an original standalone report")
        if not (source / "summary.md").exists():
            lines = [f"# {source.name}", "", "**DERIVED** from the original `summary.json`; no experiment was rerun.", "",
                     f"Recorded status: {summary.get('status', 'not recorded')}",
                     f"Recorded optimizer updates: {summary.get('optimizer_updates', 'not recorded')}", "",
                     "| Held-out metric | Mean | 95% interval |", "|---|---:|---|" ]
            for name, value in summary.get("evaluation", {}).get("metrics", {}).items():
                lines.append(f"| {name} | {value.get('mean')} | {value.get('ci95')} |")
            lines += ["", "Intervals and limitations are inherited from the source report. PickScore is an automated score; these are development evaluations, not independent human preference measurements.",
                      "", "Availability and missing original artifacts are listed in `manifest.json`.", ""]
            (destination / "summary.md").write_text("\n".join(lines))
            derived("summary.md", [source / "summary.json"], "Human-readable rendering of existing summary fields only")

    log = source / "train.jsonl"
    rows = [json.loads(line) for line in log.read_text().splitlines() if line.strip()] if log.is_file() else []
    if rows and not (source / "training.csv").exists():
        columns = sorted(set().union(*(row.keys() for row in rows)))
        with (destination / "training.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=columns)
            writer.writeheader()
            for row in rows:
                writer.writerow({k: json.dumps(v, separators=(",", ":")) if isinstance(v, (list, dict)) else v for k, v in row.items()})
        derived("training.csv", [log], "CSV export of all JSONL records, including retry events; nested values remain JSON; absent and null fields render as empty cells, with original JSONL retained")
    successful = [row for row in rows if isinstance(row.get("step"), int) and isinstance(row.get("loss"), (int, float))]
    if successful and (not (source / "metrics.png").exists() or not (source / "metrics.pdf").exists()):
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        config = read_json(source / "train-config.json") or {}
        fig, axes = plt.subplots(2, 2, figsize=(10, 6), constrained_layout=True)
        steps = [r["step"] for r in successful]
        for name in ("loss", "transport"):
            axes[0, 0].plot(steps, [r.get(name, float("nan")) for r in successful], label=name, lw=.9)
        if "preservation_weight" in config:
            axes[0, 0].plot(steps, [config["preservation_weight"] * r.get("preservation", float("nan")) for r in successful], label="weighted preservation", lw=.8)
        axes[0, 0].set_title("Scalar objective components")
        axes[0, 0].legend(fontsize=8)
        axes[0, 1].plot(steps, [r.get("grad_norm", float("nan")) for r in successful], lw=.8)
        axes[0, 1].set_yscale("symlog", linthresh=1)
        if "max_grad_norm" in config:
            axes[0, 1].axhline(config["max_grad_norm"], color="red", ls="--", lw=.8, label="clip threshold")
            axes[0, 1].legend(fontsize=8)
        axes[0, 1].set_title("Pre-clipping gradient norm")
        axes[1, 0].plot(steps, [r.get("pickscore_gain", float("nan")) for r in successful], lw=.8)
        axes[1, 0].axhline(0, color="black", lw=.5)
        axes[1, 0].set_title("Training-sample PickScore gain")
        axes[1, 1].plot(steps, [r.get("preservation", float("nan")) for r in successful], lw=.8)
        axes[1, 1].set_title("Raw complement preservation loss")
        for ax in axes.flat:
            ax.set_xlabel("Successful optimizer update")
            ax.grid(alpha=.2)
        fig.suptitle(f"{source.name}\nDERIVED from train.jsonl; prompts/noise vary across updates", fontsize=11)
        for name in ("metrics.png", "metrics.pdf"):
            if not (source / name).exists():
                fig.savefig(destination / name, dpi=150)
                inputs = [log] + ([source / "train-config.json"] if config else [])
                derived(name, inputs, "Chart of recorded successful-update values; no smoothing or held-out inference")
        plt.close(fig)

    categories = {}
    for category, patterns in CATEGORIES.items():
        included = [f for f in files if any(fnmatch.fnmatchcase(f["path"], pattern) for pattern in patterns)]
        skipped = [f for f in excluded if any(fnmatch.fnmatchcase(f["path"], pattern) for pattern in patterns)]
        status = ("partial" if included and skipped else
                  "present" if any(f["kind"] == "original" for f in included) else
                  "derived" if included else "excluded" if skipped else "missing")
        categories[category] = {"status": status, "included": [f["path"] for f in included],
                                "excluded": [f["path"] for f in skipped], "expected_patterns": patterns}
    config = read_json(source / "train-config.json") or {}
    references = {"recorded_cluster_output": config.get("output"),
                  "recorded_evaluation_checkpoint": (summary or {}).get("evaluation", {}).get("checkpoint"),
                  "verification": "Recorded references only; remote existence was not checked by this packaging script."}
    manifest = {"schema_version": 1, "availability": "partial", "kind": kind,
                "source_directory": str(source), "source_directory_exists": source.is_dir(),
                "originals_preserved_byte_for_byte": True, "files": files,
                "excluded_files": excluded, "requested_categories": categories,
                "external_references": references,
                "notes": ["Missing original artifacts are not reconstructed or claimed to exist.",
                          "train-config.json is the actual saved training config; it is not renamed or represented as an original resolved-config file.",
                          "Tensor banks, full image datasets, and model/optimizer checkpoints belong in the separate cluster archive, not this Git bundle.",
                          "Derived JSON reports wrap the exact summary field and identify their source; no missing metrics were invented."]}
    write_json(destination / "manifest.json", manifest)
    return {"path": str(destination.name), "source": str(source), "source_exists": source.is_dir(),
            "files": len(files), "bytes": sum(f["bytes"] for f in files),
            "manifest_sha256": sha(destination / "manifest.json"), "availability": "partial"}


def collection_summary(repo):
    """Publish only an allowlisted receipt; keep connection details private."""
    inventories = sorted((repo / "output" / ".collection").glob("*/inventory.json"))
    if not inventories:
        return None
    source = inventories[-1]
    inventory = read_json(source)
    if inventory.get("status") in {"inventoried", "transferring"}:
        raise ValueError("Wait for the active collection to finish before packaging")
    regular = [entry for entry in inventory["entries"] if entry["kind"] == "file"]
    matched = 0
    for entry in regular:
        folder = repo / "output" if entry["source"] == "output" else repo / "output" / "cluster-logs"
        path = folder / entry["path"]
        if path.is_file() and not path.is_symlink() and path.stat().st_size == entry["bytes"]:
            matched += 1
    return {
        "schema_version": 1,
        "artifact_kind": "derived",
        "source": "Private collector inventory; connection details and source filenames withheld",
        "private_original_sha256": sha(source),
        "recorded_status": inventory["status"],
        "local_size_verification": "passed" if matched == len(regular) else "partial",
        "selected_files": len(regular),
        "size_matched_files": matched,
        "selected_bytes": sum(entry["bytes"] for entry in regular),
        "checkpoint_mode": inventory["checkpoint_mode"],
        "runs": [run["name"] for run in inventory["runs"]],
        "scheduler_log_files": sum(entry["source"] == "logs" for entry in regular),
        "intermediate_checkpoints_omitted": sum(len(run.get("omitted_checkpoints", [])) for run in inventory["runs"]),
        "inventory_error_count": len(inventory.get("errors", [])),
        "inventory_warning_count": len(inventory.get("warnings", [])),
        "scope": "Selected final checkpoints and regular files under the listed run directories, plus scheduler logs. External image references are not automatically collected. Git includes compact sanitized reports; model/tensor/image data remain private.",
        "verification_limit": "File type and size matched to the remote inventory. This receipt does not claim remote content-hash verification.",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--project-root", type=Path, help="Parent project containing runs/pilot SFT results")
    parser.add_argument("--output", type=Path, help="New bundle directory; existing bundles are never overwritten")
    parser.add_argument("--max-file-mib", type=float, default=8)
    args = parser.parse_args()
    repo = args.repo_root.resolve()
    project = args.project_root.resolve() if args.project_root else repo.parent
    output = args.output.resolve() if args.output else repo / "results" / "training-artifacts"
    if output.exists():
        raise SystemExit(f"Refusing to overwrite an existing bundle: {output}; choose --output NEW_DIRECTORY")
    receipt = collection_summary(repo)
    output.mkdir(parents=True)
    jobs = [(repo / "output" / name, name, "run") for name in RUNS]
    jobs += [(repo / "output" / name, name, "analysis") for name in ("analysis-100-vs-1000", "method-audit")]
    jobs += [(repo / "output" / "cluster-logs", "scheduler-logs", "scheduler-logs")]
    jobs += [(project / "runs" / "pilot" / name, name, "sft-report") for name in ("sft", "sft-pickscore-evaluation", "sft-pickscore-analysis")]
    runs = [package(source, output / name, kind, int(args.max_file_mib * 1024 * 1024)) for source, name, kind in jobs]
    index = {"schema_version": 1, "availability": "partial", "source_repo": str(repo),
             "source_project": str(project), "runs": runs,
             "policy": "Compact original reports plus explicitly derived convenience files; no model weights or full image datasets.",
             "packager": {"path": str(Path(__file__).resolve()), "sha256": sha(Path(__file__))}}
    if receipt is not None:
        write_json(output / "collection-summary.json", receipt)
        index["collection_summary"] = {"path": "collection-summary.json", "sha256": sha(output / "collection-summary.json")}
    write_json(output / "manifest.json", index)
    readme = ["# Training evidence bundle", "", "This is a **partial local collection**, not a complete training archive. Every subdirectory has a manifest recording source paths, byte counts, SHA-256 hashes, requested artifact availability, and derivation provenance. Original files are copied byte for byte; the source runs are unchanged.", "",
              "## Available collections", "", "| Collection | Source found locally | Included files |", "|---|---|---:|"]
    readme += [f"| [{r['path']}]({r['path']}/manifest.json) | {r['source_exists']} | {r['files']} |" for r in runs]
    readme += ["", "## Reading the evidence", "", "- `summary.json`, `train.jsonl`, `evaluation.jsonl`, saved configs, diagnostics, and previews are original wherever available.",
               "- Missing `summary.md`, `training.csv`, and `metrics.png`/`.pdf` are derived from saved records only. Extracted geometry/evaluation reports are explicitly marked DERIVED and retain the source field in a `report` wrapper.",
               "- A missing `resolved-config.json` remains missing. The actual `train-config.json` is retained under its original name. Missing environment, data provenance, stage, and scheduler logs are identified, not fabricated.",
               "- Model weights, optimizer checkpoints, tensor banks (`geometry.pt`, `comparison-features.pt`), and full image datasets are excluded from GitHub. Their absence locally does not establish absence on the cluster. Recorded cluster references are unverified pointers.",
               "- The 100- and 1000-update OT runs use 256-pixel/10-step sampling. The saved SFT score evaluation uses 512-pixel/30-step images and a different preprocessing path. Their effect sizes must not be treated as a controlled method comparison.",
               "- Training curves vary prompt and noise at each update. Scalar loss ratios do not establish parameter-gradient balance. PickScore is an automated score, and validation reuse makes these development results.",
               "- Synthetic results test constructed feature-space examples, not real image quality or a proven cause of a pilot failure. Original analysis scripts remain at the source paths identified in the manifests; they were not relocated with broken relative imports.",
               "", "## Rebuild and verify", "", "Use `python scripts/package_training_artifacts.py --project-root /path/to/project --output /path/to/NEW_bundle` from this repository. The script needs matplotlib, never downloads data, refuses to overwrite a bundle, and verifies original copy hashes. Missing source directories produce manifests describing the missing evidence.", ""]
    (output / "README.md").write_text("\n".join(readme))
    for record in runs:
        directory = output / record["path"]
        manifest = read_json(directory / "manifest.json")
        for file in manifest["files"]:
            assert sha(directory / file["path"]) == file["sha256"]
            if file["kind"] == "original":
                assert sha(Path(file["source"])) == file["sha256"]
    privacy = sanitize_bundle(output, repo, project)
    runs = read_json(output / "manifest.json")["runs"]
    print(json.dumps({"output": str(output), "collections": len(runs),
                      "included_files": sum(r["files"] for r in runs),
                      "bytes": sum(r["bytes"] for r in runs), "availability": "partial", "verification": "all hashes passed", "privacy": privacy}, indent=2))


if __name__ == "__main__":
    main()
