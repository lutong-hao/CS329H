"""Publish portable artifact copies while retaining private-source hash provenance.

This module never opens source run directories. It only edits an existing bundle.
The CLI requires an existing private backup before modifying a published bundle.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re


TEXT = {".json", ".jsonl", ".csv", ".txt", ".md", ".log", ".out", ".err"}
JOB_ID_KEYS = frozenset({"jobid", "slurmjobid", "slurmarrayjobid", "slurmarraytaskid",
                         "schedulerjobid", "batchjobid"})
HOST_KEYS = frozenset({"hostname", "host", "nodename", "nodelist", "slurmnodelist",
                       "slurmjobnodelist", "slurmclustername", "clusterhostname"})
ACCOUNT_KEYS = frozenset({"username", "account", "slurmjobuser", "slurmjobaccount"})
HASH_NOTE = ("public_sha256 and sha256 identify the published file. private_original_sha256 "
             "identifies the untouched original input when available; pre_redaction_sha256 "
             "identifies the packaged file before privacy edits. Embedded measurement hashes "
             "and derived input hashes continue to identify private originals, not redacted "
             "public serializations. Numeric experiment metrics are unchanged. Recognized "
             "numeric scheduler job identifiers are identity metadata and become JOB_ID.")


def identity_key(key):
    return re.sub(r"[^a-z0-9]", "", str(key).lower())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def numbers(value, path=()):
    """Compare numeric experiment data, excluding explicit scheduler-ID fields.

    Only named identity fields are exempt. Seeds, steps, model/version numbers,
    memory, ranks, timings and losses remain subject to exact preservation.
    """
    if path and identity_key(path[-1]) in JOB_ID_KEYS:
        return []
    if isinstance(value, bool):
        return []
    if isinstance(value, (int, float)):
        return [(path, value)]
    if isinstance(value, dict):
        return [pair for key, child in value.items() for pair in numbers(child, path + (key,))]
    if isinstance(value, list):
        return [pair for key, child in enumerate(value) for pair in numbers(child, path + (key,))]
    return []


def numeric_records(path, text):
    if path.suffix == ".json":
        return numbers(json.loads(text))
    if path.suffix == ".jsonl":
        return [numbers(json.loads(line)) for line in text.splitlines() if line.strip()]
    return None


class Redactor:
    def __init__(self, repo, project):
        self.roots = sorted(((str(repo.resolve()), "input:repo"),
                             (str(project.resolve()), "input:project")),
                            key=lambda pair: len(pair[0]), reverse=True)

    def text(self, value):
        for root, replacement in self.roots:
            value = value.replace(root, replacement)
        # Generic shared-storage shape: remove server and personal account.
        value = re.sub(r"/[^/\s\"'<>`]+/share/data/[^/\s\"'<>`]+", "/CLUSTER_STORAGE", value)
        value = re.sub(r"/(?:Users|home)/[^/\s\"'<>`]+", "/LOCAL_HOME", value)
        value = re.sub(r"\b[A-Za-z0-9_.-]+@(?:[A-Za-z0-9-]+\.)+[A-Za-z]{2,}\b",
                       "ACCOUNT@CLUSTER_HOST", value)
        # Institutional/internal fully qualified hosts can also occur bare.
        value = re.sub(r"\b(?:[A-Za-z0-9-]+\.)+(?:edu|internal|local)\b", "CLUSTER_HOST", value)
        # Scheduler contexts, not arbitrary long integers (which may be seeds).
        value = re.sub(r"(?i)(\bsubmitted\s+batch\s+job\s+)\d+(?:_\d+)?", r"\1JOB_ID", value)
        value = re.sub(r"(?i)(\bJOB\s+)\d+(?:_\d+)?(?=\s+ON\s+)", r"\1JOB_ID", value)
        value = re.sub(r"(?i)(\bJOB\s+JOB_ID\s+ON\s+)[A-Za-z0-9_.\[\],-]+", r"\1CLUSTER_HOST", value)
        value = re.sub(r"(?i)(\b(?:SLURM_(?:ARRAY_)?JOB_ID|SLURM_ARRAY_TASK_ID|JobId|job_id)\s*[=:]\s*)\d+(?:_\d+)?",
                       r"\1JOB_ID", value)
        # JSON snippets embedded in plain-text logs do not pass through value().
        value = re.sub(r'(?i)("(?:job_id|jobId|slurm_job_id|slurm_array_job_id|slurm_array_task_id)"\s*:\s*)\d+',
                       r'\1"JOB_ID"', value)
        value = re.sub(r'(?i)("(?:hostname|host|nodename|nodelist|slurm_nodelist)"\s*:\s*")[^"\n]+',
                       r'\1CLUSTER_HOST', value)
        value = re.sub(r"(?i)(\b(?:hostname|NodeName|NodeList|SLURM_NODELIST|SLURM_JOB_NODELIST)\s*[=:]\s*)[A-Za-z0-9_.\[\],-]+",
                       r"\1CLUSTER_HOST", value)
        value = re.sub(r"(?i)(Starting environment setup on\s+)[A-Za-z0-9_.-]+", r"\1CLUSTER_HOST", value)
        # Raw scheduler filenames remain in manifest source references even when
        # the packager publishes the content as log-001.out, log-002.out, etc.
        value = re.sub(r"(?i)(\b[A-Za-z][A-Za-z0-9_.-]*[-_])\d{5,}(?=\.(?:out|err)\b)",
                       r"\1JOB_ID", value)
        value = re.sub(r"(?i)(/slurmd?/job)\d+(?=/|\b)", r"\1-JOB_ID", value)
        return value

    def value(self, value):
        if isinstance(value, str):
            return self.text(value)
        if isinstance(value, list):
            return [self.value(item) for item in value]
        if isinstance(value, dict):
            result = {}
            for key, item in value.items():
                normalized = identity_key(key)
                if normalized in JOB_ID_KEYS and item is not None:
                    result[key] = "JOB_ID"
                elif normalized in HOST_KEYS and item is not None:
                    result[key] = "CLUSTER_HOST"
                elif normalized in ACCOUNT_KEYS and item is not None:
                    result[key] = "ACCOUNT"
                else:
                    result[key] = self.value(item)
            return result
        return value

    def document(self, path, text):
        """Keep JSON valid when a numeric job identifier becomes a placeholder."""
        if path.suffix == ".json":
            before = json.loads(text)
            after = self.value(before)
            return text if before == after else json.dumps(after, indent=2, allow_nan=False) + "\n"
        if path.suffix == ".jsonl":
            lines = []
            for line in text.splitlines(keepends=True):
                if not line.strip():
                    lines.append(line)
                    continue
                before = json.loads(line)
                after = self.value(before)
                lines.append(line if before == after else json.dumps(after, allow_nan=False) + "\n")
            return "".join(lines)
        return self.text(text)


def public_readme(bundle, index):
    lines = ["# Training evidence bundle", "",
             "This is a **partial public collection** of recorded results. Personal filesystem roots, account names and connection targets have been replaced with portable placeholders. Private source downloads remain untouched. Public copies with redactions are explicitly identified; they are not claimed to be byte-identical originals.", "",
             "## Available collections", "", "| Collection | Source available when collected | Included files |", "|---|---|---:|"]
    lines += [f"| [{row['path']}]({row['path']}/manifest.json) | {row['source_exists']} | {row['files']} |" for row in index["runs"]]
    if "collection_summary" in index:
        lines += ["", "The [local collection receipt](collection-summary.json) records the selected downloads and local file-size verification. The local archive includes final checkpoints and image data; this public bundle includes compact evidence only. The receipt does not claim remote content-hash verification."]
    lines += ["", "## Provenance and availability", "",
              "- Each manifest records public hashes and byte counts, private-original hashes where applicable, redaction status, derivation inputs, and missing artifacts. Embedded experiment fingerprints retain their original private-input meaning; they are not recomputed from sanitized paths.",
              "- `input:repo/...` and `input:project/...` are portable source references. `/CLUSTER_STORAGE/...`, `/LOCAL_HOME/...` and `ACCOUNT@CLUSTER_HOST` are placeholders, not usable access credentials. No public mapping to private paths is provided.",
              "- `summary.md`, `training.csv`, and metrics charts are derived convenience files where missing from the original run. Extracted geometry/evaluation reports are labeled DERIVED. Numerical experiment values are unchanged by privacy edits; numeric scheduler job IDs are the explicit identity-metadata exception and are replaced with `JOB_ID`.",
              "- Missing resolved configurations, environment snapshots, data manifests, stage records and logs remain missing. Saved training configurations retain their original filenames but may contain redacted paths.",
              "- Checkpoints, tensor banks and full image datasets belong in a separate private archive. Local absence does not establish remote absence, and recorded external references are unverified placeholders.",
              "", "## Interpretation", "",
              "OT runs use 256-pixel/10-step sampling; the saved SFT evaluation uses 512-pixel/30-step images and a different preprocessing path. Their effect sizes are not a controlled method comparison. Training curves change prompts/noise at each update; scalar loss ratios do not establish gradient balance. PickScore is automated, and reused validation results are development evidence. Synthetic controls do not prove a cause of image-level results.",
              "", "## Reproduction", "",
              "[Packaging script](../../scripts/package_training_artifacts.py) and [privacy transformations](../../scripts/artifact_privacy.py) build public bundles without changing source runs. Use `python scripts/package_training_artifacts.py --project-root /path/to/project --output /path/to/NEW_bundle`. Never package a source directory while its download is in progress.",
              "", "Portable analysis entry points: [run comparison](../../scripts/compare_training_runs.py) and [synthetic objective controls](../../scripts/synthetic_transport_probe.py).", ""]
    (bundle / "README.md").write_text("\n".join(lines))


def sanitize_bundle(bundle, repo, project):
    bundle, repo, project = Path(bundle), Path(repo), Path(project)
    redactor = Redactor(repo, project)
    index = json.loads((bundle / "manifest.json").read_text())
    changed, numeric_checked = 0, 0
    # Preserve pre-publication metadata before making any changes.
    manifests = {row["path"]: json.loads((bundle / row["path"] / "manifest.json").read_text())
                 for row in index["runs"]}
    for name, manifest in manifests.items():
        directory = bundle / name
        for record in manifest["files"]:
            path = directory / record["path"]
            before_hash, before_size = sha(path), path.stat().st_size
            if before_hash != record.get("public_sha256", record["sha256"]):
                raise ValueError(f"Input bundle hash mismatch: {name}/{record['path']}")
            was_changed = False
            if path.suffix.lower() in TEXT:
                before = path.read_text()
                after = redactor.document(path, before)
                old_numbers = numeric_records(path, before)
                if old_numbers is not None:
                    if old_numbers != numeric_records(path, after):
                        raise AssertionError(f"Numeric data changed: {name}/{record['path']}")
                    numeric_checked += 1
                if before != after:
                    path.write_text(after)
                    changed += 1
                    was_changed = True
            record.setdefault("pre_redaction_sha256", before_hash)
            record.setdefault("pre_redaction_bytes", before_size)
            if record["kind"] in {"original", "redacted"}:
                record.setdefault("private_original_sha256", before_hash)
                record.setdefault("private_original_bytes", before_size)
                if was_changed:
                    record["kind"] = "redacted"
            record["redacted"] = record.get("redacted", False) or was_changed
            record["public_sha256"] = record["sha256"] = sha(path)
            record["bytes"] = path.stat().st_size
            record["hash_scope"] = "public_sha256/sha256: public file; private_original/pre_redaction: private pre-publication bytes"
            for dependency in record.get("inputs", []):
                dependency["hash_scope"] = "private_original_input"
            if record["redacted"]:
                record["privacy_transform"] = "Personal roots, hosts, accounts and scheduler IDs replaced; numeric experiment metrics retained"
        manifest = redactor.value(manifest)
        manifest["schema_version"] = 3
        manifest["originals_preserved_byte_for_byte"] = False
        manifest["private_originals_untouched"] = True
        manifest["public_copies_may_be_redacted"] = True
        manifest["hash_provenance"] = HASH_NOTE
        manifest["numeric_identity_exceptions"] = sorted(JOB_ID_KEYS)
        for item in manifest.get("excluded_files", []):
            if item.get("sha256"):
                item["hash_scope"] = "private_original_excluded_file"
        for category in manifest["requested_categories"].values():
            entries = [entry for entry in manifest["files"] if entry["path"] in category["included"]]
            category["contains_redacted_files"] = any(entry["redacted"] for entry in entries)
        save(directory / "manifest.json", manifest)
    index = redactor.value(index)
    index["schema_version"] = 3
    index["privacy"] = {"private_sources_untouched": True, "public_numeric_experiment_metrics_unchanged": True,
                        "numeric_identity_exceptions": sorted(JOB_ID_KEYS),
                        "transformations": "Portable roots, anonymous hosts/accounts and scheduler job IDs", "hash_provenance": HASH_NOTE}
    index["policy"] = "Privacy-sanitized reports plus clearly derived convenience files; no model weights or full image datasets"
    if "collection_summary" in index:
        receipt_path = bundle / index["collection_summary"]["path"]
        if sha(receipt_path) != index["collection_summary"]["sha256"]:
            raise ValueError("Collection receipt hash mismatch")
    for row in index["runs"]:
        manifest = json.loads((bundle / row["path"] / "manifest.json").read_text())
        row["manifest_sha256"] = sha(bundle / row["path"] / "manifest.json")
        row["bytes"] = sum(file["bytes"] for file in manifest["files"])
    for key, filename in (("packager", "package_training_artifacts.py"), ("privacy_transform", "artifact_privacy.py")):
        index[key] = {"path": f"scripts/{filename}", "sha256": sha(repo / "scripts" / filename)}
    save(bundle / "manifest.json", index)
    public_readme(bundle, index)
    for row in index["runs"]:
        manifest_path = bundle / row["path"] / "manifest.json"
        assert sha(manifest_path) == row["manifest_sha256"]
        for entry in json.loads(manifest_path.read_text())["files"]:
            assert sha(manifest_path.parent / entry["path"]) == entry["public_sha256"] == entry["sha256"]
    return {"changed_files": changed, "numeric_json_files_verified": numeric_checked,
            "public_hashes_verified": True, "private_sources_read": False}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--repo-root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--project-root", type=Path)
    parser.add_argument("--private-backup", type=Path, required=True,
                        help="Existing private snapshot; remains outside the public bundle")
    args = parser.parse_args()
    if not args.private_backup.is_file():
        raise SystemExit("A private backup must exist before sanitizing a published bundle")
    result = sanitize_bundle(args.bundle, args.repo_root, args.project_root or args.repo_root.parent)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
