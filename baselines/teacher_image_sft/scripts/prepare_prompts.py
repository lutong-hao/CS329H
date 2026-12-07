#!/usr/bin/env python3
"""Build reproducible, disjoint prompt manifests using only the standard library.

Supported sources: a .json list of strings or objects with a ``prompt`` field,
.jsonl/.ndjson rows in the same forms, or a plain text file with one prompt per
line. All prompts from --test-input are reserved, including test prompts not
selected into the requested test subset. --exclude removes prompts from train
and validation only; it never changes the official test pool.

Example:
    python scripts/prepare_prompts.py --input hp_train.json \
        --test-input hp_test.json --output-dir data/prompts

Use --demo for tiny hand-written smoke-test inputs, never for research results.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import random
import sys
import tempfile
import unicodedata
from typing import Any, Iterable, Iterator, Sequence, TextIO


DEMO_TRAIN = (
    "A red bicycle parked beside a white garden fence.",
    "A watercolor painting of a sailboat on a quiet lake.",
    "A ceramic blue mug on a wooden kitchen table.",
    "A golden retriever running through a field of daisies.",
    "A snowy mountain village at sunrise.",
    "A futuristic greenhouse with rows of leafy vegetables.",
    "A pencil drawing of an old stone bridge.",
    "Three oranges in a glass bowl on a purple cloth.",
    "A tiny library inside the trunk of a giant tree.",
    "A photograph of a lighthouse during a cloudy afternoon.",
    "A friendly robot watering a balcony garden.",
    "An oil painting of a violin resting on a velvet chair.",
)
DEMO_TEST = (
    "A black cat sleeping on a yellow windowsill.",
    "A paper sculpture of a blue whale suspended in a gallery.",
    "Two hot air balloons floating over a desert canyon.",
    "A close-up photograph of a dew-covered fern.",
)


def clean_prompt(prompt: str) -> str:
    """Keep display casing while standardizing Unicode and whitespace."""
    return " ".join(unicodedata.normalize("NFKC", prompt).split())


def normalize_prompt(prompt: str) -> str:
    """Identity used for deduplication, leakage prevention, and content IDs."""
    return clean_prompt(prompt).casefold()


def prompt_id(prompt: str) -> str:
    return hashlib.sha256(normalize_prompt(prompt).encode("utf-8")).hexdigest()


def add_prompt(grouped: dict[str, str], prompt: str) -> None:
    display = clean_prompt(prompt)
    key = normalize_prompt(prompt)
    if not key:
        raise ValueError("A source contains an empty prompt.")
    if key not in grouped or display < grouped[key]:
        grouped[key] = display


def group_prompts(prompts: Iterable[str]) -> dict[str, str]:
    """Choose display text independently of source row ordering."""
    grouped: dict[str, str] = {}
    for prompt in prompts:
        add_prompt(grouped, prompt)
    return grouped


def row_prompt(row: Any, location: str) -> str:
    value = row.get("prompt") if isinstance(row, dict) else row
    if not isinstance(value, str) or not clean_prompt(value):
        raise ValueError(f"{location}: expected a nonempty string or an object with a string 'prompt'.")
    return value


def iter_json_array(
    stream: TextIO, *, chunk_size: int = 64 * 1024,
    max_row_chars: int = 16 * 1024 * 1024, location: str = "JSON input",
) -> Iterator[Any]:
    """Stream a JSON array of prompt objects/strings without retaining pair rows.

    At most one record plus a read buffer is retained. The record-size limit
    prevents a malformed/truncated row from growing the buffer to file size.
    A valid prompt record must fit within 16 Mi characters by default.
    """
    if chunk_size < 1 or max_row_chars < 1:
        raise ValueError("JSON chunk size and row limit must be positive.")
    decoder = json.JSONDecoder()
    buffer = ""
    position = 0
    absolute_offset = 0
    eof = False

    def refill() -> None:
        nonlocal buffer, position, absolute_offset, eof
        absolute_offset += position
        buffer = buffer[position:]
        position = 0
        chunk = stream.read(chunk_size)
        if chunk:
            buffer += chunk
        else:
            eof = True

    def skip_whitespace() -> None:
        nonlocal position
        while True:
            while position < len(buffer) and buffer[position] in " \t\r\n":
                position += 1
            if position < len(buffer) or eof:
                return
            refill()

    def error(message: str) -> ValueError:
        return ValueError(f"{location}: {message} (character {absolute_offset + position}).")

    skip_whitespace()
    if position == len(buffer) or buffer[position] != "[":
        raise error("JSON input must be a list of prompt strings or objects")
    position += 1
    skip_whitespace()
    if position < len(buffer) and buffer[position] == "]":
        position += 1
    else:
        while True:
            skip_whitespace()
            if position == len(buffer):
                raise error("truncated JSON array; expected a prompt row")
            # Prompt rows can only be objects or strings. Checking the prefix
            # also avoids interpreting a number split at a chunk boundary.
            if buffer[position] not in '{"':
                raise error("expected a prompt string or object; trailing commas are not allowed")
            while True:
                try:
                    row, end = decoder.raw_decode(buffer, position)
                except json.JSONDecodeError as exc:
                    if eof:
                        raise error(f"invalid or truncated JSON row: {exc.msg}") from exc
                    if len(buffer) - position >= max_row_chars:
                        raise error(f"invalid or oversized JSON row exceeds {max_row_chars} characters") from exc
                    refill()
                    continue
                if end - position > max_row_chars:
                    raise error(f"JSON row exceeds {max_row_chars} characters")
                position = end
                yield row
                break
            skip_whitespace()
            if position == len(buffer):
                raise error("truncated JSON array; expected ',' or ']'")
            separator = buffer[position]
            position += 1
            if separator == "]":
                break
            if separator != ",":
                raise error("expected ',' or ']' after a prompt row")

    skip_whitespace()
    if position != len(buffer):
        raise error("unexpected content after the JSON array")


def hash_source(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_source(path: Path) -> tuple[dict[str, str], dict[str, Any]]:
    path = path.expanduser().resolve()
    initial_stat = path.stat()
    source_hash = hash_source(path)
    grouped: dict[str, str] = {}
    row_count = 0

    try:
        with path.open("r", encoding="utf-8-sig") as handle:
            if path.suffix.lower() == ".json":
                for index, row in enumerate(iter_json_array(handle, location=str(path)), 1):
                    add_prompt(grouped, row_prompt(row, f"{path}: row {index}"))
                    row_count += 1
            elif path.suffix.lower() in {".jsonl", ".ndjson"}:
                for line_number, line in enumerate(handle, 1):
                    if not line.strip():
                        continue
                    try:
                        row = json.loads(line)
                    except json.JSONDecodeError as exc:
                        raise ValueError(f"{path}: line {line_number}: invalid JSON ({exc.msg}).") from exc
                    add_prompt(grouped, row_prompt(row, f"{path}: line {line_number}"))
                    row_count += 1
            else:
                for line in handle:
                    if line.strip():
                        add_prompt(grouped, line)
                        row_count += 1
    except UnicodeDecodeError as exc:
        raise ValueError(f"{path}: source must be UTF-8 text.") from exc

    final_stat = path.stat()
    if (initial_stat.st_size, initial_stat.st_mtime_ns) != (final_stat.st_size, final_stat.st_mtime_ns):
        raise ValueError(f"{path}: input changed while it was being read; retry with a stable file.")

    return grouped, {
        "path": str(path),
        "sha256": source_hash,
        "rows": row_count,
        "unique_prompts": len(grouped),
        "duplicate_rows": row_count - len(grouped),
    }


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input", type=Path, help="Training prompt source (.json, .jsonl, or text).")
    parser.add_argument("--test-input", type=Path, help="Official held-out test source; required outside demo mode.")
    parser.add_argument("--output-dir", type=Path, default=Path("data/prompts"))
    parser.add_argument("--train-count", type=int)
    parser.add_argument("--validation-count", type=int)
    parser.add_argument("--test-count", type=int)
    parser.add_argument("--seed", type=int, default=329)
    parser.add_argument("--exclude", type=Path, action="append", default=[], help="External evaluation prompts to exclude from train/validation; repeatable.")
    parser.add_argument("--demo", action="store_true", help="Use hand-written smoke-test prompts (default counts: 8/4/4).")
    parser.add_argument("--dry-run", action="store_true", help="Validate and print the manifest without writing files.")
    parser.add_argument("--overwrite", action="store_true", help="Explicitly replace differing existing output files.")
    args = parser.parse_args(argv)
    if args.demo and (args.input is not None or args.test_input is not None):
        parser.error("--demo cannot be combined with --input or --test-input.")
    if not args.demo and (args.input is None or args.test_input is None):
        parser.error("real data requires both --input and --test-input; use --demo for a smoke test.")
    defaults = (8, 4, 4) if args.demo else (500, 50, 200)
    for name, default in zip(("train_count", "validation_count", "test_count"), defaults):
        if getattr(args, name) is None:
            setattr(args, name, default)
        if getattr(args, name) < 0:
            parser.error(f"--{name.replace('_', '-')} must be nonnegative.")
    if args.train_count + args.validation_count + args.test_count == 0:
        parser.error("request at least one prompt.")
    return args


def create_outputs(args: argparse.Namespace) -> dict[str, bytes]:
    if args.demo:
        train_pool = group_prompts(DEMO_TRAIN)
        test_pool = group_prompts(DEMO_TEST)
        inputs: dict[str, Any] = {"train": None, "test": None, "exclude": []}
        train_duplicates = test_duplicates = 0
    else:
        train_pool, train_info = read_source(args.input)
        test_pool, test_info = read_source(args.test_input)
        inputs = {"train": train_info, "test": test_info, "exclude": []}
        train_duplicates = train_info["duplicate_rows"]
        test_duplicates = test_info["duplicate_rows"]

    excluded: set[str] = set()
    for path in sorted({path.expanduser().resolve() for path in args.exclude}):
        exclusion_pool, exclusion_info = read_source(path)
        excluded.update(exclusion_pool)
        inputs["exclude"].append(exclusion_info)

    train_keys = set(train_pool)
    test_keys = set(test_pool)
    eligible_keys = sorted(train_keys - test_keys - excluded)
    needed = args.train_count + args.validation_count
    if len(eligible_keys) < needed:
        raise ValueError(
            f"Need {needed} unique training-source prompts ({args.train_count} train + "
            f"{args.validation_count} validation), but only {len(eligible_keys)} remain after "
            "reserving every test-source prompt and applying exclusions. Reduce counts explicitly or add data."
        )
    if len(test_keys) < args.test_count:
        raise ValueError(
            f"Need {args.test_count} unique test prompts, but the test source contains only "
            f"{len(test_keys)}. Reduce --test-count explicitly or provide the correct test source."
        )

    # Separate streams keep the test subset fixed when training counts change.
    random.Random(f"{args.seed}:train").shuffle(eligible_keys)
    selected_test = sorted(test_keys)
    random.Random(f"{args.seed}:test").shuffle(selected_test)
    selected = {
        "train": eligible_keys[: args.train_count],
        "validation": eligible_keys[args.train_count : needed],
        "test": selected_test[: args.test_count],
    }

    outputs: dict[str, bytes] = {}
    for split, keys in selected.items():
        pool = test_pool if split == "test" else train_pool
        rows = ({"prompt_id": prompt_id(pool[key]), "prompt": pool[key], "split": split} for key in keys)
        content = "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in rows)
        outputs[f"{split}.jsonl"] = content.encode("utf-8")

    manifest = {
        "schema_version": 1,
        "mode": "demo" if args.demo else "research",
        "notice": "Hand-written smoke-test prompts; not a research benchmark." if args.demo else "Use only with the intended official train/test source files.",
        "seed": args.seed,
        "normalization": "Unicode NFKC, collapse whitespace, casefold",
        "prompt_id": "SHA-256 of UTF-8 normalized prompt",
        "selection": "Sort normalized unique prompts, then shuffle with separate seeded train and test streams.",
        "test_policy": "Reserve every test-source prompt from train and validation, even if not selected into test.jsonl.",
        "exclusion_policy": "External exclusions affect train and validation only; test prompts are retained.",
        "inputs": inputs,
        "requested_counts": {"train": args.train_count, "validation": args.validation_count, "test": args.test_count},
        "actual_counts": {split: len(keys) for split, keys in selected.items()},
        "available_counts": {"train_and_validation": len(eligible_keys), "test": len(test_keys)},
        "source_counts": {"train_unique": len(train_keys), "test_unique": len(test_keys), "excluded_unique": len(excluded)},
        "duplicate_overlap_counts": {
            "train_duplicate_rows": train_duplicates,
            "test_duplicate_rows": test_duplicates,
            "train_test_overlap_unique": len(train_keys & test_keys),
            "train_exclusion_overlap_unique": len(train_keys & excluded),
            "test_exclusion_overlap_unique_retained": len(test_keys & excluded),
            "train_removed_by_exclusions_after_test_reservation": len((train_keys - test_keys) & excluded),
        },
        "output_sha256": {filename: hashlib.sha256(content).hexdigest() for filename, content in outputs.items()},
    }
    outputs["splits.json"] = (json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n").encode("utf-8")
    return outputs


def write_outputs(output_dir: Path, outputs: dict[str, bytes], overwrite: bool = False) -> None:
    """Check every destination before writing; identical reruns are harmless."""
    output_dir = output_dir.expanduser()
    for filename, content in outputs.items():
        destination = output_dir / filename
        if destination.is_symlink():
            raise ValueError(f"Refusing to replace symbolic link: {destination}")
        if destination.exists():
            if not destination.is_file():
                raise ValueError(f"Output destination is not a file: {destination}")
            if destination.read_bytes() != content and not overwrite:
                raise ValueError(f"Existing output differs: {destination}. Choose another directory or explicitly pass --overwrite.")
    output_dir.mkdir(parents=True, exist_ok=True)
    for filename, content in outputs.items():
        destination = output_dir / filename
        if destination.exists() and destination.read_bytes() == content:
            continue
        temporary: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(dir=output_dir, prefix=f".{filename}.", delete=False) as handle:
                temporary = Path(handle.name)
                handle.write(content)
            temporary.replace(destination)
        finally:
            if temporary is not None and temporary.exists():
                temporary.unlink()


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        outputs = create_outputs(args)
        if args.dry_run:
            print(outputs["splits.json"].decode("utf-8"), end="")
        else:
            write_outputs(args.output_dir, outputs, args.overwrite)
            mode = "DEMO smoke test" if args.demo else "research"
            print(f"Prepared {mode} prompts: {args.train_count} train, {args.validation_count} validation, {args.test_count} test in {args.output_dir}.")
        return 0
    except (OSError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
