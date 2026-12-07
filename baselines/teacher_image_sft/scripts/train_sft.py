#!/usr/bin/env python3
"""Validate a cached SDXL training set and launch single-GPU SD 1.5 LoRA SFT.

The vendored Diffusers trainer encodes teacher *pixels* with the student's VAE.
No teacher latents, reward model, test prompts, or remote experiment tracker enter
training. A dry run validates the cache and prints the command without downloads.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys
from typing import Any
import unicodedata


ROOT = Path(__file__).resolve().parents[1]
TRAINER = ROOT / "vendor/diffusers/train_text_to_image_lora.py"
RUN_FILE = "sft_run.json"
SHA256 = re.compile(r"^[a-f0-9]{64}$")
COMMIT_SHA = re.compile(r"^[a-fA-F0-9]{40}$")
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".gif", ".tif", ".tiff"}
SFT_DEFAULTS = {
    "resolution": 512,
    "rank": 8,
    "learning_rate": 1e-4,
    "train_batch_size": 1,
    "gradient_accumulation_steps": 4,
    "max_train_steps": 1000,
    "checkpointing_steps": 250,
    "checkpoints_total_limit": 3,
    "mixed_precision": "fp16",
    "dataloader_num_workers": 2,
    "lr_scheduler": "constant",
    "lr_warmup_steps": 0,
}


def digest_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def digest_json(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def read_json(path: Path) -> dict:
    with path.open(encoding="utf-8") as handle:
        value = json.load(handle)
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object: {path}")
    return value


def read_jsonl(path: Path) -> list[dict]:
    rows = []
    with path.open(encoding="utf-8") as handle:
        for number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"Invalid JSON at {path}:{number}: {error.msg}") from error
            if not isinstance(row, dict):
                raise ValueError(f"Expected an object at {path}:{number}")
            rows.append(row)
    if not rows:
        raise ValueError(f"Empty manifest: {path}")
    return rows


def normalize_prompt(text: Any) -> str:
    if not isinstance(text, str) or not text.strip():
        raise ValueError("Every prompt must have nonempty text")
    return " ".join(unicodedata.normalize("NFKC", text).split()).casefold()


def held_out_prompts(path: Path, split: str) -> tuple[set[str], set[str]]:
    rows = read_jsonl(path)
    texts, ids = set(), set()
    for row in rows:
        if row.get("split") != split:
            raise ValueError(f"Expected split={split!r} throughout {path}")
        texts.add(normalize_prompt(row.get("prompt")))
        if not isinstance(row.get("prompt_id"), str) or not row["prompt_id"]:
            raise ValueError(f"Missing prompt_id in {path}")
        ids.add(row["prompt_id"])
    return texts, ids


def training_settings(config: dict, max_train_steps: int | None = None) -> dict:
    settings = dict(SFT_DEFAULTS)
    raw = config.get("sft", {})
    if not isinstance(raw, dict):
        raise ValueError("config.sft must be an object")
    unknown = set(raw) - set(settings)
    if unknown:
        raise ValueError(f"Unknown SFT settings: {', '.join(sorted(unknown))}")
    settings.update(raw)
    if max_train_steps is not None:
        settings["max_train_steps"] = max_train_steps
    for key in ("resolution", "rank", "train_batch_size", "gradient_accumulation_steps",
                "max_train_steps", "checkpointing_steps", "checkpoints_total_limit"):
        if type(settings[key]) is not int or settings[key] <= 0:
            raise ValueError(f"sft.{key} must be a positive integer")
    for key in ("dataloader_num_workers", "lr_warmup_steps"):
        if type(settings[key]) is not int or settings[key] < 0:
            raise ValueError(f"sft.{key} must be a nonnegative integer")
    if settings["resolution"] % 8:
        raise ValueError("sft.resolution must be divisible by 8")
    learning_rate = settings["learning_rate"]
    if type(learning_rate) not in (int, float) or not math.isfinite(learning_rate) or learning_rate <= 0:
        raise ValueError("sft.learning_rate must be positive and finite")
    if settings["mixed_precision"] not in {"fp16", "bf16", "no"}:
        raise ValueError("sft.mixed_precision must be fp16, bf16, or no")
    if settings["lr_scheduler"] not in {
        "linear", "cosine", "cosine_with_restarts", "polynomial", "constant", "constant_with_warmup"
    }:
        raise ValueError("Unsupported sft.lr_scheduler")
    if type(config.get("seed")) is not int or config["seed"] < 0:
        raise ValueError("config.seed must be a nonnegative integer")
    return settings


def validate_dataset(dataset_dir: Path, validation_path: Path, test_path: Path,
                     teacher_id: str, *, verify_images: bool = True,
                     teacher_revision: str | None = None) -> dict:
    dataset_dir = dataset_dir.resolve()
    run_path = dataset_dir / "run.json"
    metadata_path = dataset_dir / "metadata.jsonl"
    run = read_json(run_path)
    rows = read_jsonl(metadata_path)
    if run.get("status") != "complete":
        raise ValueError("Teacher generation is incomplete; complete generation before SFT")
    if run.get("split") != "train" or run.get("model", {}).get("role") != "teacher":
        raise ValueError("SFT requires a teacher generation run with split='train'")
    model = run["model"]
    if model.get("id") != teacher_id or not COMMIT_SHA.fullmatch(str(model.get("resolved_revision", ""))):
        raise ValueError("Teacher model or resolved revision does not match the expected model")
    if teacher_revision and COMMIT_SHA.fullmatch(teacher_revision) and model["resolved_revision"] != teacher_revision:
        raise ValueError("Teacher cache revision does not match the configured immutable revision")
    if run.get("lora") is not None:
        raise ValueError("The teacher SFT baseline requires an unadapted teacher")
    expected = run.get("expected_samples")
    if type(expected) is not int or expected <= 0 or len(rows) != expected or run.get("completed_samples") != expected:
        raise ValueError("Teacher cache sample counts do not match its completed run")
    validation_texts, validation_ids = held_out_prompts(validation_path, "validation")
    test_texts, test_ids = held_out_prompts(test_path, "test")
    if validation_texts & test_texts or validation_ids & test_ids:
        raise ValueError("Validation and test manifests overlap")
    held_out_texts = validation_texts | test_texts
    held_out_ids = validation_ids | test_ids
    image_module = None
    if verify_images:
        try:
            from PIL import Image
        except ImportError as error:
            raise ValueError("Pillow is required to verify image decoding before training") from error
        image_module = Image
    paths, prompts, sample_keys, image_hashes = set(), {}, set(), []
    for index, row in enumerate(rows, 1):
        label = f"metadata row {index}"
        if row.get("split") != "train" or row.get("model_role") != "teacher":
            raise ValueError(f"{label}: only teacher images from split='train' may enter SFT")
        if row.get("model_id") != teacher_id or row.get("model_revision") != model["resolved_revision"]:
            raise ValueError(f"{label}: teacher identity or revision mismatch")
        if row.get("lora_sha256") is not None:
            raise ValueError(f"{label}: adapted teacher images are outside this baseline")
        if "nsfw_content_detected" not in row or (row["nsfw_content_detected"] is not None and row["nsfw_content_detected"] is not False):
            raise ValueError(f"{label}: unsafe-flagged or invalid safety result; regenerate or explicitly curate a new cache")
        text = normalize_prompt(row.get("text"))
        prompt_id = row.get("prompt_id")
        if not isinstance(prompt_id, str) or not prompt_id:
            raise ValueError(f"{label}: missing prompt_id")
        if text in held_out_texts or prompt_id in held_out_ids:
            raise ValueError(f"{label}: training prompt overlaps validation/test")
        if prompt_id in prompts and prompts[prompt_id] != text:
            raise ValueError(f"{label}: one prompt_id maps to multiple texts")
        prompts[prompt_id] = text
        sample_index = row.get("sample_index")
        if type(sample_index) is not int or sample_index < 0:
            raise ValueError(f"{label}: invalid sample_index")
        if type(row.get("seed")) is not int or row["seed"] < 0:
            raise ValueError(f"{label}: invalid sample seed")
        sample_key = (prompt_id, sample_index)
        if sample_key in sample_keys:
            raise ValueError(f"{label}: duplicate prompt/sample pair")
        sample_keys.add(sample_key)
        relative_path = row.get("file_name")
        if not isinstance(relative_path, str) or not relative_path or Path(relative_path).is_absolute() or ".." in Path(relative_path).parts:
            raise ValueError(f"{label}: file_name must be a relative image path inside the cache")
        path = (dataset_dir / relative_path).resolve()
        if not path.is_relative_to(dataset_dir) or not path.is_file() or path.suffix.lower() not in IMAGE_EXTENSIONS:
            raise ValueError(f"{label}: missing image or path escapes the dataset: {relative_path}")
        if path in paths:
            raise ValueError(f"{label}: duplicate image path")
        paths.add(path)
        actual_hash = digest_file(path)
        if not SHA256.fullmatch(str(row.get("image_sha256", ""))) or actual_hash != row["image_sha256"]:
            raise ValueError(f"{label}: image SHA256 mismatch: {relative_path}")
        image_hashes.append((relative_path, actual_hash))
        if image_module is not None:
            try:
                with image_module.open(path) as image:
                    image.verify()
                with image_module.open(path) as image:
                    image.load()
            except Exception as error:
                raise ValueError(f"{label}: image cannot be decoded: {relative_path}") from error
    if run.get("selected_prompts") != len(prompts):
        raise ValueError("Teacher cache selected prompt count is inconsistent")
    samples_per_prompt = run.get("generation", {}).get("samples_per_prompt")
    if type(samples_per_prompt) is not int or samples_per_prompt <= 0:
        raise ValueError("Teacher run must record positive generation.samples_per_prompt")
    expected_keys = {(prompt_id, sample_index) for prompt_id in prompts for sample_index in range(samples_per_prompt)}
    if sample_keys != expected_keys:
        raise ValueError("Teacher cache has missing or unexpected prompt/sample pairs")
    discovered = {path.resolve() for path in dataset_dir.rglob("*")
                  if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS}
    if discovered != paths:
        raise ValueError("Unlisted image files exist in the dataset; imagefolder would train on unvalidated samples")
    fingerprint = {
        "metadata_sha256": digest_file(metadata_path),
        "generation_run_sha256": digest_file(run_path),
        "images": sorted(image_hashes),
    }
    return {
        "path": str(dataset_dir), "samples": len(rows), "prompts": len(prompts),
        "sha256": digest_json(fingerprint), "metadata_sha256": fingerprint["metadata_sha256"],
        "generation_run_sha256": fingerprint["generation_run_sha256"], "teacher": model,
    }


def build_command(config: dict, settings: dict, dataset_dir: Path, output_dir: Path,
                  revision: str, resume: str | None = None, trainer: Path = TRAINER) -> list[str]:
    student = config["models"]["student"]
    command = [sys.executable, str(trainer.resolve()),
               "--pretrained_model_name_or_path", student["id"], "--revision", revision,
               "--train_data_dir", str(dataset_dir.resolve()), "--image_column", "image",
               "--caption_column", "text", "--output_dir", str(output_dir.resolve()),
               "--seed", str(config["seed"]), "--center_crop", "--gradient_checkpointing",
               "--report_to", "tensorboard", "--logging_dir", "logs"]
    for key, value in settings.items():
        command.extend((f"--{key}", str(value)))
    if student.get("variant"):
        command.extend(("--variant", student["variant"]))
    if resume is not None:
        command.extend(("--resume_from_checkpoint", resume))
    return command


def resolve_checkpoint(output_dir: Path, requested: str | None) -> str | None:
    if requested is None:
        if output_dir.exists() and any(output_dir.iterdir()):
            raise ValueError("Output directory is nonempty; use a new directory or --resume-from-checkpoint")
        return None
    if not (output_dir / RUN_FILE).is_file():
        raise ValueError("Resume requires the original sft_run.json")
    if requested == "latest":
        checkpoints = [path for path in output_dir.glob("checkpoint-*")
                       if path.is_dir() and re.fullmatch(r"checkpoint-\d+", path.name)]
        if not checkpoints:
            raise ValueError("No checkpoint exists; refusing to silently restart training")
        path = max(checkpoints, key=lambda item: int(item.name.split("-")[1]))
    else:
        path = Path(requested)
        if path.parent == Path("."):
            path = output_dir / path
        if path.resolve().parent != output_dir.resolve() or not re.fullmatch(r"checkpoint-\d+", path.name):
            raise ValueError("Resume checkpoint must be a checkpoint-N directory within this output directory")
    if not path.is_dir() or not any(path.iterdir()):
        raise ValueError("Resume checkpoint is missing or empty")
    required = ("model.safetensors", "optimizer.bin", "scheduler.bin", "random_states_0.pkl",
                "pytorch_lora_weights.safetensors")
    missing = [name for name in required if not (path / name).is_file() or (path / name).stat().st_size == 0]
    if missing:
        raise ValueError(f"Resume checkpoint is incomplete; missing: {', '.join(missing)}")
    return path.name


def validate_resume_spec(previous: dict, current: dict) -> None:
    if previous.get("spec") != current:
        changed = sorted(key for key in set(previous.get("spec", {})) | set(current)
                         if previous.get("spec", {}).get(key) != current.get(key))
        raise ValueError(f"Resume specification changed ({', '.join(changed)}); use a new output directory")


def validate_completed_run(output_dir: Path, previous: dict, current: dict) -> None:
    """Reuse only a complete, unchanged experiment with its verified final adapter."""
    if previous.get("schema_version") != 1 or previous.get("status") != "complete" or previous.get("returncode") != 0:
        raise ValueError("Existing SFT run is not a successfully completed experiment")
    validate_resume_spec(previous, current)
    if previous.get("spec_sha256") != digest_json(current):
        raise ValueError("Completed SFT specification checksum mismatch")
    adapter = output_dir / "pytorch_lora_weights.safetensors"
    expected_hash = previous.get("lora_sha256", "")
    if not SHA256.fullmatch(str(expected_hash)) or not adapter.is_file() or adapter.stat().st_size == 0:
        raise ValueError("Completed SFT run is missing its final adapter or checksum")
    if digest_file(adapter) != expected_hash:
        raise ValueError("Completed SFT adapter checksum mismatch")


def write_manifest(path: Path, value: dict) -> None:
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(path)


def runtime_versions() -> dict:
    versions = {"python": sys.version.split()[0]}
    for package in ("torch", "torchvision", "diffusers", "transformers", "accelerate", "peft", "datasets",
                    "huggingface-hub", "numpy", "Pillow", "safetensors"):
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = "not installed"
    return versions


def verify_trainer(trainer: Path) -> str:
    if not trainer.is_file():
        raise ValueError(f"Vendored Diffusers trainer is missing: {trainer}")
    provenance = read_json(trainer.parent / "source.json")
    matches = [entry for entry in provenance.get("files", []) if entry.get("file") == trainer.name]
    actual = digest_file(trainer)
    if len(matches) != 1 or matches[0].get("sha256") != actual:
        raise ValueError("Vendored trainer checksum differs from source.json; verify source before launching")
    return actual


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/pilot.json")
    parser.add_argument("--dataset-dir", type=Path, default=ROOT / "runs/teacher_train")
    parser.add_argument("--validation-prompts", type=Path, default=ROOT / "data/prompts/validation.jsonl")
    parser.add_argument("--test-prompts", type=Path, default=ROOT / "data/prompts/test.jsonl")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "runs/sft")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--max-train-steps", type=int)
    parser.add_argument("--resume-from-checkpoint", help="latest or checkpoint-N inside --output-dir")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    config = read_json(args.config)
    settings = training_settings(config, args.max_train_steps)
    student = config["models"]["student"]
    if not isinstance(student.get("id"), str) or not student["id"]:
        raise ValueError("config.models.student.id is required")
    requested_revision = student.get("revision", "main")
    if not isinstance(requested_revision, str) or not requested_revision:
        raise ValueError("config.models.student.revision must be nonempty")
    trainer_sha256 = verify_trainer(TRAINER)
    dataset = validate_dataset(args.dataset_dir, args.validation_prompts, args.test_prompts,
                               config["models"]["teacher"]["id"], verify_images=not args.dry_run,
                               teacher_revision=config["models"]["teacher"].get("revision"))
    complete_manifest = args.output_dir / RUN_FILE
    existing = read_json(complete_manifest) if complete_manifest.is_file() else None
    reuse_complete = existing is not None and existing.get("status") == "complete" and args.resume_from_checkpoint is None
    checkpoint = None if reuse_complete else resolve_checkpoint(args.output_dir, args.resume_from_checkpoint)
    if checkpoint and int(checkpoint.split("-")[1]) >= settings["max_train_steps"]:
        raise ValueError("Checkpoint already reached max_train_steps; no additional training is needed")
    if checkpoint and settings["mixed_precision"] == "fp16":
        scaler = args.output_dir / checkpoint / "scaler.pt"
        if not scaler.is_file() or scaler.stat().st_size == 0:
            raise ValueError("fp16 resume requires a nonempty scaler.pt checkpoint")
    previous = existing if (checkpoint or reuse_complete) else None
    revision = previous["spec"]["student"]["resolved_revision"] if previous else requested_revision
    versions = runtime_versions()
    if not args.dry_run and not reuse_complete:
        import torch
        if not torch.cuda.is_available():
            raise ValueError("This training setup requires a CUDA GPU; submit it inside a GPU allocation")
        if int(os.environ.get("WORLD_SIZE", "1")) != 1:
            raise ValueError("Use one process and one GPU for this baseline")
        if settings["mixed_precision"] == "bf16" and not torch.cuda.is_bf16_supported():
            raise ValueError("bf16 is unsupported by this GPU; use fp16")
        if not previous and not COMMIT_SHA.fullmatch(requested_revision):
            from huggingface_hub import HfApi
            revision = HfApi().model_info(student["id"], revision=requested_revision).sha
        if not COMMIT_SHA.fullmatch(str(revision)):
            raise ValueError("Could not resolve the student checkpoint to an immutable commit")
    spec = {
        "config": config, "settings": settings, "dataset": dataset,
        "held_out_manifests": {"validation_sha256": digest_file(args.validation_prompts),
                               "test_sha256": digest_file(args.test_prompts)},
        "student": {"id": student["id"], "requested_revision": requested_revision,
                    "resolved_revision": revision, "variant": student.get("variant")},
        "trainer_sha256": trainer_sha256, "runtime_versions": versions,
        "preprocessing": {"center_crop": True, "random_flip": False},
    }
    if previous:
        validate_resume_spec(previous, spec)
    if reuse_complete:
        validate_completed_run(args.output_dir, previous, spec)
        print(f"Reusing completed SFT run with matching experiment and verified adapter: {args.output_dir.resolve()}")
        return 0
    command = build_command(config, settings, args.dataset_dir, args.output_dir, revision, checkpoint, TRAINER)
    print(f"Validated {dataset['samples']} teacher training images across {dataset['prompts']} prompts.")
    print(f"Effective batch size: {settings['train_batch_size'] * settings['gradient_accumulation_steps']} (one GPU)")
    print(shlex.join(command), flush=True)
    if args.dry_run:
        print("Dry run only: image hashes verified; decoding/CUDA checks and revision resolution happen at launch.")
        return 0
    args.output_dir.mkdir(parents=True, exist_ok=True)
    now = datetime.now(timezone.utc).isoformat()
    manifest = {"schema_version": 1, "status": "running", "spec": spec, "spec_sha256": digest_json(spec),
                "created_at": previous["created_at"] if previous else now, "updated_at": now,
                "command": command, "resumed_from": checkpoint}
    manifest_path = args.output_dir / RUN_FILE
    write_manifest(manifest_path, manifest)
    try:
        completed = subprocess.run(command, check=False)
        result = completed.returncode
        if result == 0 and not (args.output_dir / "pytorch_lora_weights.safetensors").is_file():
            raise ValueError("Trainer exited without the expected LoRA weights")
        manifest["status"] = "complete" if result == 0 else "failed"
        manifest["returncode"] = result
        if result == 0:
            manifest["lora_sha256"] = digest_file(args.output_dir / "pytorch_lora_weights.safetensors")
        return result
    except BaseException:
        manifest["status"] = "interrupted_or_failed"
        raise
    finally:
        manifest["updated_at"] = datetime.now(timezone.utc).isoformat()
        write_manifest(manifest_path, manifest)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (ValueError, KeyError, OSError, ImportError) as error:
        print(f"SFT setup error: {error}", file=sys.stderr)
        sys.exit(2)
