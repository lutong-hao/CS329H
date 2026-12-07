#!/usr/bin/env python3
"""Create a local HTML comparison of matching generated prompt/sample IDs."""
import argparse
import hashlib
import html
import json
import os
from pathlib import Path
from urllib.parse import quote


def file_sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_run(directory):
    directory = directory.resolve()
    run = json.loads((directory / "run.json").read_text())
    if run.get("status") != "complete":
        raise ValueError(f"Generation is incomplete: {directory}")
    if run.get("model", {}).get("role") not in ("teacher", "student"):
        raise ValueError(f"Invalid model role: {directory}")
    expected = run.get("expected_samples")
    if type(expected) is not int or expected < 1 or run.get("completed_samples") != expected:
        raise ValueError(f"Invalid completed sample counts: {directory}")
    rows, paths = {}, set()
    for line in (directory / "metadata.jsonl").read_text().splitlines():
        row = json.loads(line)
        if not isinstance(row, dict):
            raise ValueError(f"Invalid metadata row in {directory}")
        if not isinstance(row.get("prompt_id"), str) or not row["prompt_id"] or not isinstance(row.get("text"), str) or not row["text"].strip():
            raise ValueError(f"Missing prompt identity/text in {directory}")
        if type(row.get("sample_index")) is not int or row["sample_index"] < 0 or type(row.get("seed")) is not int or row["seed"] < 0:
            raise ValueError(f"Invalid sample index/seed in {directory}")
        key = (row["prompt_id"], row["sample_index"])
        if key in rows:
            raise ValueError(f"Duplicate sample {key} in {directory}")
        relative_path = row.get("file_name")
        if not isinstance(relative_path, str) or not relative_path or Path(relative_path).is_absolute() or ".." in Path(relative_path).parts:
            raise ValueError(f"Invalid image filename in {directory}")
        path = (directory / relative_path).resolve()
        if not path.is_relative_to(directory) or not path.is_file():
            raise ValueError(f"Missing or invalid image path in {directory}")
        if path in paths:
            raise ValueError(f"Duplicate image path in {directory}")
        paths.add(path)
        if file_sha256(path) != row.get("image_sha256"):
            raise ValueError(f"Image checksum mismatch: {path}")
        for field, value in (("split", run.get("split")), ("model_role", run["model"]["role"]),
                             ("model_id", run["model"].get("id")),
                             ("model_revision", run["model"].get("resolved_revision")),
                             ("lora_sha256", run["lora"]["sha256"] if run.get("lora") else None)):
            if field not in row or row[field] != value:
                raise ValueError(f"Metadata {field} differs from run.json in {directory}")
        if "nsfw_content_detected" not in row or (row["nsfw_content_detected"] is not None and type(row["nsfw_content_detected"]) is not bool):
            raise ValueError(f"Invalid safety result in {directory}")
        rows[key] = (row, path)
    if len(rows) != expected:
        raise ValueError(f"Metadata count differs from completed run in {directory}")
    prompts = {key[0] for key in rows}
    samples_per_prompt = run.get("generation", {}).get("samples_per_prompt")
    if type(samples_per_prompt) is not int or samples_per_prompt < 1:
        raise ValueError(f"Invalid samples_per_prompt in {directory}")
    expected_keys = {(prompt_id, index) for prompt_id in prompts for index in range(samples_per_prompt)}
    if set(rows) != expected_keys or len(prompts) != run.get("selected_prompts"):
        raise ValueError(f"Incomplete or inconsistent prompt/sample grid in {directory}")
    return run, rows


def validate_comparison(runs):
    """Teacher settings may differ; student runs must form a paired comparison."""
    reference_run, reference_rows = runs[0][1:]
    keys = set(reference_rows)
    for label, run, rows in runs[1:]:
        if run["split"] != reference_run["split"] or set(rows) != keys:
            raise ValueError(f"{label} has different splits or prompt/sample IDs; compare matching splits and sample counts")
        for key in keys:
            if rows[key][0]["text"] != reference_rows[key][0]["text"]:
                raise ValueError(f"Prompt text differs for {key}")
    students = [(label, run, rows) for label, run, rows in runs if run["model"]["role"] == "student"]
    if len(students) > 1:
        first_label, first_run, first_rows = students[0]
        for label, run, rows in students[1:]:
            for field in ("id", "resolved_revision"):
                if run["model"].get(field) != first_run["model"].get(field):
                    raise ValueError(f"Student model {field} differs between {first_label} and {label}")
            if run["generation"] != first_run["generation"]:
                raise ValueError(f"Student generation settings differ between {first_label} and {label}")
            for key in keys:
                if rows[key][0]["seed"] != first_rows[key][0]["seed"]:
                    raise ValueError(f"Student seeds differ for {key} between {first_label} and {label}")
    return keys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="append", required=True, metavar="LABEL=DIR")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-prompts", type=int, default=50)
    args = parser.parse_args()
    if args.max_prompts < 1:
        parser.error("--max-prompts must be positive")
    try:
        runs = []
        for item in args.run:
            label, sep, directory = item.partition("=")
            if not sep or not label or not directory:
                raise ValueError("Use --run 'Label=directory'")
            run, rows = load_run(Path(directory))
            runs.append((label, run, rows))
        keys = validate_comparison(runs)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        selected = set(sorted({key[0] for key in keys})[:args.max_prompts])
        parts = ['<!doctype html><meta charset="utf-8"><title>SPOT baseline comparison</title>',
                 '<style>body{font:16px system-ui;background:#f5f5f3;color:#202520;margin:32px}h1{font-size:26px}table{border-collapse:collapse;width:100%;table-layout:fixed}td,th{padding:12px;vertical-align:top;border-bottom:1px solid #ccc}img{width:100%;height:auto;max-width:512px}small{display:block;color:#555}.prompt{background:#e6eae5;text-align:left}</style>',
                 '<h1>Baseline comparison</h1><p>Qualitative inspection; images are displayed at equal widths. '
                 'The teacher and student may generate different compositions for the same numeric seed. '
                 'Original and adapted student runs use matched seeds and generation settings.</p>',
                 '<table><thead><tr>' + ''.join('<th>'+html.escape(label)+'</th>' for label,_,_ in runs) + '</tr></thead><tbody>']
        for key in sorted(keys):
            if key[0] not in selected:
                continue
            row = runs[0][2][key][0]
            parts.append(f'<tr><th class="prompt" colspan="{len(runs)}">{html.escape(row["text"])} <small>Sample {key[1]}</small></th></tr><tr>')
            for _, _, rows in runs:
                record, path = rows[key]
                src = quote(os.path.relpath(path, args.output.parent.resolve()), safe="/")
                flagged = ' · safety flagged' if record.get('nsfw_content_detected') else ''
                parts.append(f'<td><a href="{src}"><img loading="lazy" src="{src}" alt="{html.escape(record["text"], quote=True)}"></a><small>Seed {record["seed"]}{flagged}</small></td>')
            parts.append('</tr>')
        parts.append('</tbody></table>')
        args.output.write_text('\n'.join(parts)+'\n')
        print(args.output.resolve())
    except (ValueError, KeyError, OSError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
