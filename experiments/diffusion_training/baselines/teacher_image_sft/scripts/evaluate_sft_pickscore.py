#!/usr/bin/env python3
"""Score paired saved original/SFT images with pinned, frozen PickScore."""
import argparse
from contextlib import contextmanager
import hashlib
import importlib.metadata
import io
import json
import math
import os
from pathlib import Path
import random
import re
import statistics
import sys
import tempfile
import time

# Support both direct script execution and import without importing torch.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.compare import file_sha256, load_run, validate_comparison


MODEL = "yuvalkirstain/PickScore_v1"
MODEL_REVISION = "a4e4367c6dfa7288a00c550414478f865b875800"
PROCESSOR = "laion/CLIP-ViT-H-14-laion2B-s32B-b79K"
PROCESSOR_REVISION = "1c2b8495b28150b8a4922ee1c8edee224c284c0c"
MODEL_CARD = f"https://huggingface.co/{MODEL}/blob/{MODEL_REVISION}/README.md"
OWNED_FILES = {"provenance.json", "pair-scores.jsonl", "per-prompt.json", "report.json", ".evaluation.lock"}


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     allow_nan=False).encode()).hexdigest()


def log(event, **fields):
    print(json.dumps(dict(event=event, **fields), allow_nan=False), file=sys.stderr, flush=True)


def read_json(path):
    def reject(value):
        raise ValueError(f"Non-finite JSON value in {path}: {value}")
    return json.loads(path.read_text(), parse_constant=reject)


def atomic_text(path, text):
    descriptor, temporary = tempfile.mkstemp(prefix=".pickscore-tmp-", dir=path.parent)
    try:
        with os.fdopen(descriptor, "w") as stream:
            stream.write(text)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def write_json(path, value):
    atomic_text(path, json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")


def scheduler_settings(run):
    settings = dict(run.get("scheduler_config", {}))
    if not settings:
        raise ValueError("Missing saved scheduler configuration")
    # Diffusers saves this set in arbitrary list order; it is not a timestep setting.
    if "_use_default_values" in settings:
        settings["_use_default_values"] = sorted(settings["_use_default_values"])
    return settings


def pair_runs(original, sft):
    """Hash every image and enforce one complete, matched original/SFT grid."""
    original, sft = Path(original).resolve(), Path(sft).resolve()
    first, first_rows = load_run(original)
    second, second_rows = load_run(sft)
    if first["model"]["role"] != "student" or second["model"]["role"] != "student":
        raise ValueError("Both inputs must be student generation runs")
    if first.get("lora") is not None or not isinstance(second.get("lora"), dict):
        raise ValueError("Expected an original run without LoRA and an SFT run with LoRA provenance")
    if not re.fullmatch(r"[0-9a-f]{64}", str(second["lora"].get("sha256"))):
        raise ValueError("SFT adapter checksum is missing or invalid")
    expected_base = {key: first["model"].get(key) for key in ("id", "resolved_revision")}
    if second["lora"].get("base_model") != expected_base:
        raise ValueError("SFT adapter base model differs from the original student")
    if not re.fullmatch(r"[0-9a-f]{40}", str(expected_base["resolved_revision"])):
        raise ValueError("Student model revision is not an immutable commit")
    keys = validate_comparison([("Original", first, first_rows), ("SFT", second, second_rows)])
    if scheduler_settings(first) != scheduler_settings(second):
        raise ValueError("Saved scheduler configurations differ")
    manifest = first.get("source_manifest", {}).get("sha256")
    if not re.fullmatch(r"[0-9a-f]{64}", str(manifest)) or manifest != second.get("source_manifest", {}).get("sha256"):
        raise ValueError("Prompt source manifest checksums differ or are missing")
    for name in ("height", "width", "num_inference_steps", "samples_per_prompt"):
        if type(first["generation"].get(name)) is not int or first["generation"][name] < 1:
            raise ValueError(f"Invalid generation setting {name}")
    pairs, prompt_text = [], {}
    for key in sorted(keys):
        a, a_path = first_rows[key]
        b, b_path = second_rows[key]
        if key[0] in prompt_text and prompt_text[key[0]] != a["text"]:
            raise ValueError(f"Inconsistent text within prompt {key[0]}")
        prompt_text[key[0]] = a["text"]
        item = dict(prompt_id=key[0], sample_index=key[1], seed=a["seed"], text=a["text"],
                    original_image_sha256=a["image_sha256"], sft_image_sha256=b["image_sha256"],
                    original_image=str(a_path), sft_image=str(b_path),
                    original_safety_flag=a["nsfw_content_detected"], sft_safety_flag=b["nsfw_content_detected"])
        item["pair_fingerprint"] = fingerprint(item)
        pairs.append(item)
    sources = {}
    for label, directory, run in (("original", original, first), ("sft", sft, second)):
        sources[label] = dict(directory=str(directory), run_sha256=file_sha256(directory / "run.json"),
                              metadata_sha256=file_sha256(directory / "metadata.jsonl"), run=run)
    return pairs, sources


def win_value(gain):
    return 1.0 if gain > 0 else 0.0 if gain < 0 else 0.5


def validate_cache(path, pairs, provenance_fingerprint):
    if not path.exists():
        return {}
    expected = {pair["pair_fingerprint"]: pair for pair in pairs}
    cached = {}
    for line_number, line in enumerate(path.read_text().splitlines(), 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
            key = row["pair_fingerprint"]
            if key not in expected or key in cached or row.get("provenance_fingerprint") != provenance_fingerprint:
                raise ValueError("unknown/duplicate pair or changed scoring provenance")
            if any(row.get(field) != value for field, value in expected[key].items()):
                raise ValueError("cached pair identity differs from verified images")
            for field in ("original_score", "sft_score", "gain", "win"):
                if type(row.get(field)) not in (int, float) or not math.isfinite(row[field]):
                    raise ValueError(f"non-finite or missing {field}")
            if row["gain"] != row["sft_score"] - row["original_score"] or row["win"] != win_value(row["gain"]):
                raise ValueError("cached score difference/win is inconsistent")
            cached[key] = row
        except (ValueError, KeyError, TypeError) as error:
            raise ValueError(f"Invalid score cache {path}:{line_number}: {error}") from error
    return cached


def percentile(ordered, fraction):
    position = (len(ordered) - 1) * fraction
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (position - lower)


def summarize(scores, bootstrap=20000, seed=329):
    if not scores or type(bootstrap) is not int or bootstrap < 1:
        raise ValueError("Nonempty scores and a positive bootstrap count are required")
    grouped = {}
    for row in scores:
        grouped.setdefault(row["prompt_id"], []).append(row)
    prompts = []
    for prompt_id, rows in sorted(grouped.items()):
        prompts.append(dict(prompt_id=prompt_id, text=rows[0]["text"], samples=len(rows),
            original_score=statistics.fmean(row["original_score"] for row in rows),
            sft_score=statistics.fmean(row["sft_score"] for row in rows),
            gain=statistics.fmean(row["gain"] for row in rows),
            sample_win_fraction=statistics.fmean(row["win"] for row in rows)))
    metrics = ("original_score", "sft_score", "gain", "sample_win_fraction")
    distribution = {metric: [] for metric in metrics}
    rng, count = random.Random(seed), len(prompts)
    for _ in range(bootstrap):
        selected = [prompts[rng.randrange(count)] for _ in range(count)]
        for metric in metrics:
            distribution[metric].append(statistics.fmean(row[metric] for row in selected))
    estimates = {}
    for metric in metrics:
        ordered = sorted(distribution[metric])
        estimates[metric] = dict(mean=statistics.fmean(row[metric] for row in prompts),
                                ci95=[percentile(ordered, .025), percentile(ordered, .975)])
    return prompts, dict(prompts=count, image_pairs=len(scores), metrics=estimates,
        image_pair_wins=sum(row["gain"] > 0 for row in scores),
        image_pair_ties=sum(row["gain"] == 0 for row in scores),
        image_pair_losses=sum(row["gain"] < 0 for row in scores),
        bootstrap=dict(replicates=bootstrap, seed=seed, unit="prompt", interval="percentile, linear interpolation",
            interpretation="Resample whole prompts with replacement, retaining every matched seed pair. Equal prompt weighting; conditional on the saved SFT adapter and image samples."),
        win_definition="Per-image paired score win; exact score ties contribute 0.5. Average within each prompt, then across prompts.")


def safety_diagnostics(scores, bootstrap, seed):
    clean = [row for row in scores if row["original_safety_flag"] is False and row["sft_safety_flag"] is False]
    counts = dict(total_pairs=len(scores), jointly_unflagged_pairs=len(clean),
        original_flagged=sum(row["original_safety_flag"] is True for row in scores),
        sft_flagged=sum(row["sft_safety_flag"] is True for row in scores),
        both_flagged=sum(row["original_safety_flag"] is True and row["sft_safety_flag"] is True for row in scores),
        original_only_flagged=sum(row["original_safety_flag"] is True and row["sft_safety_flag"] is False for row in scores),
        sft_only_flagged=sum(row["sft_safety_flag"] is True and row["original_safety_flag"] is False for row in scores),
        unknown_flag_pairs=sum(row["original_safety_flag"] is None or row["sft_safety_flag"] is None for row in scores))
    sensitivity = None
    if clean:
        prompts, sensitivity = summarize(clean, bootstrap, seed)
        sensitivity["per_prompt"] = prompts
        sensitivity["interpretation"] = ("Conditional post-filter diagnostic, subject to selection bias because safety flags depend on model outputs. "
            "Only jointly unflagged pairs remain; prompts are weighted equally using their remaining pairs. The primary result includes every deployed output.")
    return dict(counts=counts, primary_analysis="All verified image pairs, including flagged outputs.",
                jointly_unflagged_sensitivity=sensitivity)


@contextmanager
def output_lock(output):
    import fcntl
    if output.exists():
        unknown = [path.name for path in output.iterdir()
                   if path.name not in OWNED_FILES and not path.name.startswith(".pickscore-tmp-")]
        substantive = [path for path in output.iterdir() if path.name != ".evaluation.lock" and not path.name.startswith(".pickscore-tmp-")]
        if unknown or (substantive and not (output / "provenance.json").exists()):
            raise ValueError(f"Output contains unrelated or unrecognized files: {output}; choose a new directory")
    output.mkdir(parents=True, exist_ok=True)
    with (output / ".evaluation.lock").open("a") as stream:
        try:
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise ValueError("Another evaluator is using this output directory") from error
        yield


def runtime(requested_device, batch_size):
    import torch
    device = requested_device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    if device == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA is unavailable; use --device cpu")
    if device == "mps" and not torch.backends.mps.is_available():
        raise ValueError("MPS is unavailable; use --device cpu")
    return device, dict(device=device, dtype="float32", autocast=False, attention="eager",
        batch_size_pairs=batch_size, torch=torch.__version__, cuda=torch.version.cuda,
        device_name=torch.cuda.get_device_name(0) if device == "cuda" else device,
        versions={name: importlib.metadata.version(name) for name in ("transformers", "Pillow", "huggingface_hub")})


def score_batches(pairs, device, batch_size, cache_dir, offline, expected_size):
    import torch
    from PIL import Image
    from transformers import CLIPModel, CLIPProcessor

    kwargs = dict(cache_dir=str(cache_dir), local_files_only=offline)
    log("loading_model", device=device, model=MODEL, revision=MODEL_REVISION, offline=offline)
    processor = CLIPProcessor.from_pretrained(PROCESSOR, revision=PROCESSOR_REVISION, use_fast=False, **kwargs)
    model = CLIPModel.from_pretrained(MODEL, revision=MODEL_REVISION, torch_dtype=torch.float32,
                                     use_safetensors=True, attn_implementation="eager", **kwargs).eval().requires_grad_(False).to(device)
    for start in range(0, len(pairs), batch_size):
        batch, images, texts = pairs[start:start + batch_size], [], []
        for pair in batch:
            for label in ("original", "sft"):
                data = Path(pair[f"{label}_image"]).read_bytes()
                if hashlib.sha256(data).hexdigest() != pair[f"{label}_image_sha256"]:
                    raise ValueError("Image changed after input validation")
                with Image.open(io.BytesIO(data)) as image:
                    if image.size != expected_size:
                        raise ValueError(f"Image dimensions differ from generation metadata: {pair[f'{label}_image']}")
                    images.append(image.convert("RGB"))
                texts.append(pair["text"])
        image_inputs = processor(images=images, return_tensors="pt").to(device)
        text_inputs = processor(text=texts, padding=True, truncation=True, max_length=77, return_tensors="pt").to(device)
        with torch.inference_mode():
            image_features = model.get_image_features(**image_inputs)
            text_features = model.get_text_features(**text_inputs)
            image_features = image_features / image_features.norm(dim=-1, keepdim=True)
            text_features = text_features / text_features.norm(dim=-1, keepdim=True)
            scores = model.logit_scale.exp() * (image_features * text_features).sum(dim=-1)
            if not torch.isfinite(scores).all():
                raise FloatingPointError("PickScore produced non-finite scores; batch was not cached")
        values = scores.cpu().tolist()
        yield [(pair, values[2 * index], values[2 * index + 1]) for index, pair in enumerate(batch)]


def evaluate(args):
    if args.offline:
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
    pairs, sources = pair_runs(args.original, args.sft)
    log("inputs_verified", prompts=len({row['prompt_id'] for row in pairs}), pairs=len(pairs), image_hashes_verified=2 * len(pairs))
    device, numerics = runtime(args.device, args.batch_size)
    protocol = dict(schema_version=1, model=MODEL, model_revision=MODEL_REVISION,
        processor=PROCESSOR, processor_revision=PROCESSOR_REVISION, model_card=MODEL_CARD,
        preprocessing="Pinned slow CLIPProcessor on decoded RGB PIL images; text truncated at 77 tokens.",
        scoring="exp(logit_scale) * cosine(projected_image_embedding, projected_text_embedding); no pair softmax",
        runtime=numerics, sources=sources, pairs_fingerprint=fingerprint(pairs))
    identity = fingerprint(protocol)
    provenance = dict(fingerprint=identity, protocol=protocol)
    output, started = args.output.resolve(), time.monotonic()
    with output_lock(output):
        provenance_path = output / "provenance.json"
        if provenance_path.exists() and read_json(provenance_path) != provenance:
            raise ValueError("Output belongs to different inputs/scoring settings/runtime; use a new output directory")
        if not provenance_path.exists():
            write_json(provenance_path, provenance)
        scores_path = output / "pair-scores.jsonl"
        cached = validate_cache(scores_path, pairs, identity)
        remaining = [pair for pair in pairs if pair["pair_fingerprint"] not in cached]
        log("resume", cached_pairs=len(cached), remaining_pairs=len(remaining), device=device, output=str(output))
        generation = sources["original"]["run"]["generation"]
        if remaining:
            for batch in score_batches(remaining, device, args.batch_size, args.cache_dir, args.offline,
                                       (generation["width"], generation["height"])):
                for pair, original, sft in batch:
                    gain = sft - original
                    cached[pair["pair_fingerprint"]] = dict(pair, provenance_fingerprint=identity,
                        original_score=original, sft_score=sft, gain=gain, win=win_value(gain))
                ordered = [cached[pair["pair_fingerprint"]] for pair in pairs if pair["pair_fingerprint"] in cached]
                atomic_text(scores_path, "".join(json.dumps(row, sort_keys=True, allow_nan=False) + "\n" for row in ordered))
                log("scores_cached", completed_pairs=len(cached), total_pairs=len(pairs), elapsed_seconds=round(time.monotonic() - started, 2))
        scored = [cached[pair["pair_fingerprint"]] for pair in pairs]
        prompts, report = summarize(scored, args.bootstrap, args.seed)
        report.update(status="complete", provenance_fingerprint=identity, protocol=protocol,
            seconds_this_invocation=time.monotonic() - started,
            safety=safety_diagnostics(scored, args.bootstrap, args.seed),
            limitations=[
                "PickScore is an automated preference-related score, not a human preference measurement.",
                "This uses saved PNGs and standard PIL preprocessing, unlike the differentiable tensor preprocessing used in OT training/evaluation.",
                "These 512-pixel/30-step saved images must not be treated as directly comparable to 256-pixel/10-step OT runs; generation settings are recorded in provenance.",
                "Prompt-bootstrap uncertainty excludes training-run variability and additional image seeds. Reused validation prompts are development evidence, not an untouched final test.",
                "Safety-flagged images remain included; flags are recorded per pair. No post-score sample selection is performed.",
            ])
        write_json(output / "per-prompt.json", dict(provenance_fingerprint=identity, prompts=prompts))
        write_json(output / "report.json", report)
        log("complete", report=str(output / "report.json"), **report["metrics"])
        print(json.dumps(dict(report=str(output / "report.json"), prompts=report["prompts"],
                              image_pairs=report["image_pairs"], metrics=report["metrics"]), indent=2))


def main():
    project = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--original", type=Path, default=project / "runs/pilot/student_validation")
    parser.add_argument("--sft", type=Path, default=project / "runs/pilot/sft_validation")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=("auto", "cpu", "mps", "cuda"), default="auto")
    parser.add_argument("--batch-size", type=int, default=2, help="Image pairs per batch (two images per pair)")
    parser.add_argument("--cache-dir", type=Path, default=project / ".cache/pickscore-eval/hub")
    parser.add_argument("--offline", action="store_true", help="Require model and processor files already in the specified cache")
    parser.add_argument("--bootstrap", type=int, default=20000)
    parser.add_argument("--seed", type=int, default=329)
    args = parser.parse_args()
    if args.batch_size < 1 or args.bootstrap < 1:
        parser.error("--batch-size and --bootstrap must be positive")
    try:
        evaluate(args)
    except Exception as error:
        log("failed", error=f"{type(error).__name__}: {error}")
        parser.exit(1, f"Evaluation failed: {error}\n")


if __name__ == "__main__":
    main()
