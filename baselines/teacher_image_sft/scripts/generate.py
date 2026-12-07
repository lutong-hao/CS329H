#!/usr/bin/env python3
"""Generate reproducible SDXL/SD 1.5 image caches, with resumable manifests.

Heavy dependencies are imported only for a real run. ``--dry-run`` never downloads
models, initializes a GPU, or modifies the output directory.
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import platform
import re
import sys
from typing import Any


SCHEMA_VERSION = 1
DIFFUSERS_VERSION = "0.35.1"
PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def sample_seed(base_seed: int, prompt_id: str, sample_index: int) -> int:
    """Seeds are model-independent; equal seeds do not imply aligned latents."""
    key = json.dumps([base_seed, prompt_id, sample_index], ensure_ascii=False).encode()
    return int.from_bytes(hashlib.sha256(key).digest()[:8], "big") % (2**63 - 1)


def sample_filename(prompt_id: str, sample_index: int) -> str:
    # Never use an untrusted prompt ID directly as a filesystem path.
    identifier = hashlib.sha256(prompt_id.encode()).hexdigest()[:24]
    return f"{identifier}_{sample_index:06d}.png"


def positive_int(value: Any, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{label} must be a positive integer")
    return value


def read_config(path: Path, role: str) -> tuple[int, dict, dict]:
    with path.open(encoding="utf-8") as stream:
        config = json.load(stream)
    if not isinstance(config, dict):
        raise ValueError("Config must be a JSON object")
    seed = config.get("seed", 329)
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError("seed must be a nonnegative integer")
    try:
        model = dict(config["models"][role])
        generation = dict(config["generation"])
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"Config needs models.{role} and generation objects") from exc
    for field in ("id", "revision"):
        if not isinstance(model.get(field), str) or not model[field].strip():
            raise ValueError(f"models.{role}.{field} must be a nonempty string")
    for field in ("height", "width", "num_inference_steps"):
        positive_int(model.get(field), f"models.{role}.{field}")
    if model["height"] % 8 or model["width"] % 8:
        raise ValueError("Image dimensions must be divisible by 8")
    guidance = model.get("guidance_scale")
    if isinstance(guidance, bool) or not isinstance(guidance, (int, float)) or not math.isfinite(guidance) or guidance < 0:
        raise ValueError("guidance_scale must be a finite nonnegative number")
    positive_int(generation.get("samples_per_prompt"), "generation.samples_per_prompt")
    positive_int(generation.get("batch_size"), "generation.batch_size")
    if generation.get("scheduler") != "ddim":
        raise ValueError("This experiment fixes generation.scheduler to 'ddim'")
    if generation.get("precision") not in ("fp16", "bf16", "fp32"):
        raise ValueError("generation.precision must be fp16, bf16, or fp32")
    return seed, model, generation


def load_prompts(path: Path, split: str, limit: int | None = None) -> list[dict]:
    """Validate the entire file before applying a smoke-run limit."""
    if limit is not None:
        positive_int(limit, "limit")
    prompts, seen = [], set()
    with path.open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_number}: invalid JSON") from exc
            if not isinstance(row, dict):
                raise ValueError(f"{path}:{line_number}: each prompt must be an object")
            for field in ("prompt_id", "prompt"):
                if not isinstance(row.get(field), str) or not row[field].strip():
                    raise ValueError(f"{path}:{line_number}: {field} must be nonempty text")
            if row.get("split") != split:
                raise ValueError(f"{path}:{line_number}: expected split {split!r}")
            if row["prompt_id"] in seen:
                raise ValueError(f"Duplicate prompt_id {row['prompt_id']!r}")
            seen.add(row["prompt_id"])
            prompts.append({key: row[key] for key in ("prompt_id", "prompt", "split")})
    if not prompts:
        raise ValueError(f"No prompts found in {path}")
    return prompts[:limit] if limit is not None else prompts


def describe_lora(path: Path | None) -> dict | None:
    if path is None:
        return None
    path = path.resolve()
    if path.is_dir():
        weight = path / "pytorch_lora_weights.safetensors"
        if not weight.is_file():
            raise ValueError(f"LoRA directory must contain pytorch_lora_weights.safetensors: {path}")
    else:
        weight = path
    if not weight.is_file() or weight.suffix != ".safetensors":
        raise ValueError("--lora must be a local .safetensors file or a Diffusers LoRA directory")
    provenance_path = weight.parent / "sft_run.json"
    if not provenance_path.is_file():
        raise ValueError(f"LoRA must have its completed training provenance beside it: {provenance_path}")
    with provenance_path.open(encoding="utf-8") as stream:
        provenance = json.load(stream)
    digest = sha256_file(weight)
    if not isinstance(provenance, dict) or provenance.get("status") != "complete" or provenance.get("lora_sha256") != digest:
        raise ValueError("LoRA training must be complete and its recorded weight checksum must match")
    try:
        student = provenance["spec"]["student"]
        base_model = {"id": student["id"], "resolved_revision": student["resolved_revision"]}
    except (KeyError, TypeError) as exc:
        raise ValueError("LoRA provenance is missing the student base model") from exc
    if not isinstance(base_model["id"], str) or not re.fullmatch(r"[0-9a-f]{40}", str(base_model["resolved_revision"])):
        raise ValueError("LoRA provenance must identify an immutable student base revision")
    return {"path": str(weight.parent), "weight_name": weight.name, "sha256": digest,
            "base_model": base_model, "training_run_sha256": sha256_file(provenance_path)}


def build_spec(args: argparse.Namespace) -> tuple[dict, list[dict]]:
    seed, model, generation = read_config(args.config, args.model)
    samples = generation["samples_per_prompt"] if args.samples_per_prompt is None else args.samples_per_prompt
    positive_int(samples, "samples-per-prompt")
    prompts_path = (args.prompts or Path(f"data/prompts/{args.split}.jsonl")).resolve()
    prompts = load_prompts(prompts_path, args.split, args.limit)
    if args.lora is not None and args.model != "student":
        raise ValueError("--lora is supported only for the student")
    precision = generation["precision"]
    # Half precision is unsuitable for the CPU smoke path.
    if args.device == "cpu":
        precision = "fp32"
    if args.device == "mps" and precision == "bf16":
        raise ValueError("Use fp16 or fp32 for MPS generation")
    lora = describe_lora(args.lora)
    if lora is not None and lora["base_model"]["id"] != model["id"]:
        raise ValueError("LoRA base model does not match the configured student")
    if lora is not None and re.fullmatch(r"[0-9a-f]{40}", model["revision"]) and lora["base_model"]["resolved_revision"] != model["revision"]:
        raise ValueError("LoRA base revision does not match the configured student revision")
    return {
        "schema_version": SCHEMA_VERSION,
        "model": {"role": args.model, "id": model["id"], "requested_revision": model["revision"]},
        "split": args.split,
        "source_manifest": {"path": str(prompts_path), "sha256": sha256_file(prompts_path)},
        "selected_prompts": len(prompts),
        "expected_samples": len(prompts) * samples,
        "generation": {
            "seed": seed, "seed_scheme": "sha256-json-base-prompt-index-v1",
            "samples_per_prompt": samples, "batch_size": generation["batch_size"],
            "precision": precision, "scheduler": "ddim", "eta": 0.0,
            **{field: model[field] for field in ("height", "width", "guidance_scale", "num_inference_steps")},
        },
        "device": args.device,
        "lora": lora,
    }, prompts


def sample_requests(spec: dict, prompts: list[dict]) -> list[dict]:
    requests = []
    for prompt in prompts:
        for index in range(spec["generation"]["samples_per_prompt"]):
            requests.append({
                "file_name": sample_filename(prompt["prompt_id"], index),
                "text": prompt["prompt"], "prompt_id": prompt["prompt_id"],
                "split": prompt["split"], "sample_index": index,
                "seed": sample_seed(spec["generation"]["seed"], prompt["prompt_id"], index),
                "model_role": spec["model"]["role"], "model_id": spec["model"]["id"],
                "lora_sha256": spec["lora"]["sha256"] if spec["lora"] else None,
            })
    if len({row["file_name"] for row in requests}) != len(requests):
        raise ValueError("Sample filename collision")
    return requests


def validate_resume(spec: dict, previous: dict) -> None:
    """Ignore progress/runtime, but require an identical experiment definition."""
    for key, value in spec.items():
        old = previous.get(key)
        if key == "model" and isinstance(old, dict):
            old = {field: old.get(field) for field in value}
        if old != value:
            raise ValueError(f"Cannot resume: {key} differs from run.json; choose a new output directory")
    if previous.get("status") not in ("running", "complete"):
        raise ValueError("Cannot resume: invalid run status")
    revision = previous.get("model", {}).get("resolved_revision", "")
    if not re.fullmatch(r"[0-9a-f]{40}", revision):
        raise ValueError("Cannot resume: run.json is missing an immutable model revision")


def load_metadata(path: Path, repair_tail: bool = False) -> list[dict]:
    if not path.exists():
        return []
    rows, offset = [], 0
    data = path.read_bytes()
    lines = data.splitlines(keepends=True)
    for index, line in enumerate(lines):
        try:
            row = json.loads(line)
            if not isinstance(row, dict):
                raise ValueError("row must be an object")
        except (json.JSONDecodeError, UnicodeDecodeError, ValueError) as exc:
            torn_tail = index == len(lines) - 1 and not line.endswith(b"\n")
            if torn_tail and repair_tail:
                with path.open("r+b") as stream:
                    stream.truncate(offset)
                    stream.flush()
                    os.fsync(stream.fileno())
                print("Recovered interrupted final metadata write; its image will be regenerated.", file=sys.stderr)
                break
            raise ValueError(f"Corrupt metadata at line {index + 1} in {path}") from exc
        rows.append(row)
        offset += len(line)
    return rows


def validate_metadata(rows: list[dict], requests: list[dict], output_dir: Path, revision: str) -> set[str]:
    expected = {row["file_name"]: row for row in requests}
    completed = set()
    for row in rows:
        name = row.get("file_name")
        if not isinstance(name, str) or name not in expected:
            raise ValueError(f"Unexpected image in metadata: {name!r}")
        if name in completed:
            raise ValueError(f"Duplicate metadata row for {name}")
        for key, value in expected[name].items():
            if row.get(key) != value:
                raise ValueError(f"Metadata mismatch for {name}: {key}")
        if row.get("model_revision") != revision:
            raise ValueError(f"Model revision mismatch for {name}")
        if "nsfw_content_detected" not in row or (row["nsfw_content_detected"] is not None and type(row["nsfw_content_detected"]) is not bool):
            raise ValueError(f"Missing or invalid safety result for {name}")
        image_path = output_dir / name
        if not image_path.is_file():
            raise ValueError(f"Recorded image is missing: {image_path}; restore it or use a new run directory")
        with image_path.open("rb") as stream:
            signature = stream.read(8)
        if signature != PNG_SIGNATURE or sha256_file(image_path) != row.get("image_sha256"):
            raise ValueError(f"Recorded image is corrupt or changed: {image_path}")
        completed.add(name)
    return completed


def atomic_json(path: Path, data: dict) -> None:
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with temporary.open("w", encoding="utf-8") as stream:
        json.dump(data, stream, indent=2, sort_keys=True, ensure_ascii=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def append_metadata(path: Path, row: dict) -> None:
    # A valid final JSON row without a newline is accepted on resume.
    needs_separator = False
    if path.exists() and path.stat().st_size:
        with path.open("rb") as stream:
            stream.seek(-1, os.SEEK_END)
            needs_separator = stream.read(1) != b"\n"
    with path.open("ab") as stream:
        if needs_separator:
            stream.write(b"\n")
        stream.write((json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n").encode())
        stream.flush()
        os.fsync(stream.fileno())


@contextmanager
def output_lock(output_dir: Path):
    import fcntl

    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / ".generation.lock").open("a") as stream:
        try:
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise ValueError(f"Another generator is writing {output_dir}") from exc
        try:
            yield
        finally:
            fcntl.flock(stream, fcntl.LOCK_UN)


def inspect_run(spec: dict, requests: list[dict], output_dir: Path, repair_tail: bool = False) -> tuple[dict | None, set[str]]:
    run_path = output_dir / "run.json"
    if not run_path.exists():
        if output_dir.exists() and any(path.name != ".generation.lock" for path in output_dir.iterdir()):
            raise ValueError(f"Output directory contains files but no run.json: {output_dir}")
        return None, set()
    with run_path.open(encoding="utf-8") as stream:
        previous = json.load(stream)
    if not isinstance(previous, dict):
        raise ValueError("run.json must be a JSON object")
    validate_resume(spec, previous)
    rows = load_metadata(output_dir / "metadata.jsonl", repair_tail=repair_tail)
    completed = validate_metadata(rows, requests, output_dir, previous["model"]["resolved_revision"])
    if previous["status"] == "complete" and len(completed) != spec["expected_samples"]:
        raise ValueError("run.json claims completion but metadata is incomplete")
    return previous, completed


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def generate(spec: dict, requests: list[dict], output_dir: Path) -> None:
    try:
        import torch
        import diffusers
        from diffusers import DDIMScheduler, StableDiffusionPipeline, StableDiffusionXLPipeline
        from huggingface_hub import HfApi
    except ImportError as exc:
        raise RuntimeError("Install requirements.txt on the GPU machine before generation") from exc
    if diffusers.__version__ != DIFFUSERS_VERSION:
        raise RuntimeError(f"Expected diffusers=={DIFFUSERS_VERSION}, found {diffusers.__version__}")
    device = spec["device"]
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable; use a GPU allocation or --device cpu for a slow smoke run")
    if device == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("MPS is unavailable")
    if device == "cuda" and spec["generation"]["precision"] == "bf16" and not torch.cuda.is_bf16_supported():
        raise RuntimeError("This GPU does not support bf16; select fp16 in the config")
    versions = {"python": platform.python_version()}
    for name in ("torch", "diffusers", "transformers", "accelerate", "peft", "huggingface_hub", "safetensors", "Pillow"):
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    runtime = {"versions": versions, "device": device, "platform": platform.platform(),
               "gpu": torch.cuda.get_device_name(0) if device == "cuda" else None,
               "cuda": torch.version.cuda if device == "cuda" else None}
    if device == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cudnn.benchmark = False
    with output_lock(output_dir):
        previous, completed = inspect_run(spec, requests, output_dir, repair_tail=True)
        if previous is not None and len(completed) == spec["expected_samples"]:
            # A completed teacher manifest is part of the SFT dataset identity.
            # Preserve it byte-for-byte on verification-only reruns, otherwise
            # retrying generation would invalidate an existing SFT checkpoint.
            if previous["status"] != "complete":
                previous.update(status="complete", completed_samples=len(completed), updated_at=utc_now())
                atomic_json(output_dir / "run.json", previous)
            print(f"Already complete: {len(completed)} verified images in {output_dir}")
            return
        if previous is not None:
            if previous.get("runtime") != runtime:
                raise ValueError("Cannot resume with a different software/hardware environment; use a new output directory")
            run = previous
        else:
            if spec["lora"] is not None:
                revision = spec["lora"]["base_model"]["resolved_revision"]
            elif re.fullmatch(r"[0-9a-f]{40}", spec["model"]["requested_revision"]):
                # Pinned models pre-fetched on a login node need no Hub lookup
                # on compute nodes with HF_HUB_OFFLINE=1.
                revision = spec["model"]["requested_revision"]
            else:
                revision = HfApi().model_info(spec["model"]["id"], revision=spec["model"]["requested_revision"]).sha
            if not isinstance(revision, str) or not re.fullmatch(r"[0-9a-f]{40}", revision):
                raise RuntimeError("Hub did not return an immutable model commit")
            run = {**spec, "model": {**spec["model"], "resolved_revision": revision},
                   "created_at": utc_now(), "runtime": runtime}
        run.update(status="running", completed_samples=len(completed), updated_at=utc_now())
        atomic_json(output_dir / "run.json", run)
        dtype = {"fp16": torch.float16, "bf16": torch.bfloat16, "fp32": torch.float32}[spec["generation"]["precision"]]
        pipeline_class = StableDiffusionXLPipeline if spec["model"]["role"] == "teacher" else StableDiffusionPipeline
        pipe = pipeline_class.from_pretrained(spec["model"]["id"], revision=run["model"]["resolved_revision"], torch_dtype=dtype, use_safetensors=True)
        pipe.scheduler = DDIMScheduler.from_config(pipe.scheduler.config)
        if spec["lora"] is not None:
            pipe.load_lora_weights(spec["lora"]["path"], weight_name=spec["lora"]["weight_name"])
        pipe.to(device)
        pipe.enable_vae_slicing()
        run["scheduler_config"] = dict(pipe.scheduler.config)
        run["safety_checker_present"] = getattr(pipe, "safety_checker", None) is not None
        run["watermark_present"] = getattr(pipe, "watermark", None) is not None
        atomic_json(output_dir / "run.json", run)
        settings = spec["generation"]
        batch_size = settings["batch_size"]
        # Maintain original batch boundaries after a partial write. Regenerating
        # the complete affected batch avoids changing numerical batching context.
        for offset in range(0, len(requests), batch_size):
            batch = requests[offset:offset + batch_size]
            if all(row["file_name"] in completed for row in batch):
                continue
            generators = [torch.Generator(device="cpu").manual_seed(row["seed"]) for row in batch]
            with torch.inference_mode():
                result = pipe(prompt=[row["text"] for row in batch], generator=generators,
                              height=settings["height"], width=settings["width"],
                              num_inference_steps=settings["num_inference_steps"],
                              guidance_scale=settings["guidance_scale"], eta=0.0,
                              output_type="pil", return_dict=True)
            flags = getattr(result, "nsfw_content_detected", None)
            if len(result.images) != len(batch) or (flags is not None and len(flags) != len(batch)):
                raise RuntimeError("Pipeline returned an unexpected number of images or safety flags")
            for index, (request, generated_image) in enumerate(zip(batch, result.images)):
                if request["file_name"] in completed:
                    continue
                image_path = output_dir / request["file_name"]
                temporary = image_path.with_name(f".{image_path.name}.{os.getpid()}.tmp")
                generated_image.save(temporary, format="PNG")
                with temporary.open("rb") as stream:
                    os.fsync(stream.fileno())
                os.replace(temporary, image_path)
                row = {**request, "model_revision": run["model"]["resolved_revision"],
                       "image_sha256": sha256_file(image_path),
                       "nsfw_content_detected": bool(flags[index]) if flags is not None else None}
                append_metadata(output_dir / "metadata.jsonl", row)
                completed.add(request["file_name"])
                if row["nsfw_content_detected"]:
                    print(f"Safety checker flagged {request['file_name']}; retained the pipeline output and flag.", file=sys.stderr)
            run.update(completed_samples=len(completed), updated_at=utc_now())
            atomic_json(output_dir / "run.json", run)
            print(f"{len(completed)}/{spec['expected_samples']} images saved", flush=True)
        # Verify the saved cache, not just the in-memory counter, before certifying it.
        rows = load_metadata(output_dir / "metadata.jsonl")
        validate_metadata(rows, requests, output_dir, run["model"]["resolved_revision"])
        run.update(status="complete", completed_samples=len(rows), updated_at=utc_now())
        atomic_json(output_dir / "run.json", run)
        print(f"Complete: {len(rows)} images in {output_dir}")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/pilot.json"))
    parser.add_argument("--model", choices=("teacher", "student"), required=True)
    parser.add_argument("--split", choices=("train", "validation", "test"), required=True)
    parser.add_argument("--prompts", type=Path, help="Defaults to data/prompts/{split}.jsonl")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--lora", type=Path, help="Student LoRA .safetensors file or directory")
    parser.add_argument("--limit", type=int, help="Use the first N prompts; use a separate output directory")
    parser.add_argument("--samples-per-prompt", type=int)
    parser.add_argument("--device", choices=("cuda", "cpu", "mps"), default="cuda")
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    try:
        args = parse_args(argv)
        spec, prompts = build_spec(args)
        requests = sample_requests(spec, prompts)
        output_dir = args.output_dir.resolve()
        if args.dry_run:
            previous, completed = inspect_run(spec, requests, output_dir)
            print(json.dumps({"dry_run": True, "downloads": False, "output_dir": str(output_dir),
                              "spec": spec, "verified_existing_samples": len(completed),
                              "remaining_samples": len(requests) - len(completed),
                              "resolved_revision": previous["model"]["resolved_revision"] if previous else "resolved at execution",
                              "first_sample": requests[0]}, indent=2, ensure_ascii=False))
        else:
            generate(spec, requests, output_dir)
        return 0
    except (ValueError, OSError, RuntimeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
