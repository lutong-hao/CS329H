"""Matched SD1.5 LoRA Diffusion-DPO with explicit training-only preferences.

CPU preparation reuses verified training-only scores from the original tensor
scorer. GPU training is offline and never uses held-out preferences. The loss
uses the official implementation's mean epsilon-MSE convention and -beta/2
scaling: https://github.com/SalesforceAIResearch/DiffusionDPO/blob/main/train.py
Paper: https://arxiv.org/abs/2311.12908

New preparations save periodic adapters and exact optimizer/scaler/RNG state.
--stop-after-updates bounds execution without changing the planned training budget.
Historical schema-1 runs retain their final-only restart behavior.
Matched 512px experiments require fresh strict-FP32 geometry and PickScore
scores computed with the same student-resolution image policy; historical
256px sources retain their original precision and preprocessing contracts.
"""
from __future__ import annotations

import argparse
from collections import Counter, OrderedDict
from contextlib import contextmanager, nullcontext
import hashlib
import json
import math
import os
from pathlib import Path
import re
import random
import shutil
import tempfile
import time
import unicodedata

from .config import Config, fingerprint, protocol

PAPER = "https://arxiv.org/abs/2311.12908"
IMPLEMENTATION = "https://github.com/SalesforceAIResearch/DiffusionDPO/blob/main/train.py"
SOURCE_FILES = ("resolved-config.json", "data/comparisons.jsonl", "data/selection.json",
                "prepared-models.json", "geometry.pt", "comparison-features.pt", "protocol.json")
MATCHED_RESOLUTIONS = (256, 512)


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text())


def read_rows(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def atomic_text(path, text):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(text)
    temporary.replace(path)


def write_json(path, value):
    atomic_text(path, json.dumps(value, indent=2, allow_nan=False) + "\n")


def append(path, value):
    with Path(path).open("a") as stream:
        stream.write(json.dumps(value, allow_nan=False) + "\n")


def positive(value, name, *, integer=False, allow_zero=False):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"{name} must be finite and numeric")
    if integer and (not isinstance(value, int) or value < 1):
        raise ValueError(f"{name} must be a positive integer")
    if value < 0 or (value == 0 and not allow_zero):
        raise ValueError(f"{name} must be {'nonnegative' if allow_zero else 'positive'}")
    return value


def training_rows(rows, expected_train=500, expected_heldout=50, *, min_images=2, max_images=2):
    """Validate immutable pair/split identity; never infer preferences here."""
    counts = {"train": 0, "heldout": 0}
    prompts, image_hashes = set(), set()
    for index, row in enumerate(rows):
        if row.get("split") not in counts:
            raise ValueError("Every comparison must explicitly be train or heldout")
        counts[row["split"]] += 1
        prompt = row.get("prompt")
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("Empty comparison prompt")
        key = " ".join(unicodedata.normalize("NFKC", prompt).split()).casefold()
        if key in prompts:
            raise ValueError("Duplicate normalized prompt or train/heldout overlap")
        prompts.add(key)
        if type(row.get("prompt_id")) is not int or row["prompt_id"] != index:
            raise ValueError("Comparison prompt IDs must preserve source row order")
        count = len(row.get("images", []))
        if not min_images <= count <= max_images or len(row.get("image_sha256", [])) != count:
            raise ValueError(f"Each comparison must contain {min_images}..{max_images} hashed images")
        if len(set(row["images"])) != count or len(set(row["image_sha256"])) != count:
            raise ValueError("Duplicate image in a comparison")
        if image_hashes.intersection(row["image_sha256"]):
            raise ValueError("Duplicate image or train/heldout image overlap")
        image_hashes.update(row["image_sha256"])
    if counts != {"train": expected_train, "heldout": expected_heldout}:
        raise ValueError(f"Expected {expected_train} train/{expected_heldout} heldout comparisons, got {counts}")
    return [row for row in rows if row["split"] == "train"]


def split_quotas(source, selection):
    """Require explicit source quotas; only historical pilot caches use 500/50."""
    requests = []
    request_path = Path(source) / "request.json"
    if request_path.exists():
        requests.append(read_json(request_path))
    if "request" in selection:
        requests.append(selection["request"])
    quotas = []
    for request in requests:
        train, heldout = request.get("train_pairs"), request.get("eval_pairs")
        positive(train, "source train_pairs", integer=True)
        positive(heldout, "source eval_pairs", integer=True)
        quotas.append((train, heldout))
    if quotas and any(value != quotas[0] for value in quotas):
        raise ValueError("Source request and data-selection split quotas disagree")
    train, heldout = quotas[0] if quotas else (500, 50)
    if "counts" in selection and selection["counts"] != {"train": train, "heldout": heldout}:
        raise ValueError("Source selection counts differ from requested split quotas")
    return train, heldout


def image_path(source, name):
    relative = Path(name)
    if relative.is_absolute() or ".." in relative.parts:
        raise ValueError("Cached image path must stay inside source/data")
    data_root = (Path(source) / "data").resolve()
    path = (data_root / relative).resolve()
    if not path.is_relative_to(data_root) or not path.is_file():
        raise ValueError("Cached image is missing or escapes source/data")
    return path


def validate_source(source, pairing_policy="original_pairs", *, expected_config=None):
    source = Path(source).resolve()
    cfg = Config.load(source / "resolved-config.json")
    supported_steps = (10, 20) if cfg.student_resolution == 512 else (10,)
    if (cfg.student_resolution not in MATCHED_RESOLUTIONS or cfg.student_steps not in supported_steps
            or (cfg.student_guidance, cfg.lora_rank) != (7.5, 8)):
        raise ValueError("Matched baseline requires resolution256or512, DDIM10 (or 20 at 512px), CFG7.5 and rank8")
    if cfg.student_resolution == 512 and (
            cfg.precision != "fp32" or not cfg.strict_numerics
            or cfg.teacher_image_policy != "student_resolution"):
        raise ValueError("512px DPO requires strict FP32 and student_resolution teacher preprocessing with fresh score/geometry banks")
    if expected_config is not None:
        keys = ("student_resolution", "teacher_image_policy", "precision", "strict_numerics",
                "student_steps", "student_guidance", "lora_rank")
        changed = [key for key in keys if getattr(cfg, key) != getattr(expected_config, key)]
        if changed:
            raise ValueError("Prepared DPO resolution/precision policy differs from source: " + ", ".join(changed))
    if cfg.strict_numerics:
        from .integrity import verify_geometry_receipt
        verify_geometry_receipt(source, cfg)
    for name in ("student_revision", "pickscore_revision", "processor_revision"):
        if not re.fullmatch(r"[0-9a-f]{40}", getattr(cfg, name)):
            raise ValueError(f"Source {name} must be a pinned model commit")
    hashes = {name: sha(source / name) for name in SOURCE_FILES}
    for name in ("request.json", "train-prompts.jsonl"):
        if (source / name).is_file():
            hashes[name] = sha(source / name)
    if cfg.strict_numerics:
        hashes['numerics-geometry.json'] = sha(source / 'numerics-geometry.json')
        hashes['geometry-integrity.json'] = sha(source / 'geometry-integrity.json')
    if hashes["data/comparisons.jsonl"] != cfg.comparison_manifest_sha256:
        raise ValueError("Source comparison manifest differs from resolved config")
    selection = read_json(source / "data/selection.json")
    if selection["manifest_sha256"] != cfg.comparison_manifest_sha256:
        raise ValueError("Source selection manifest hash mismatch")
    rows = read_rows(source / "data/comparisons.jsonl")
    if pairing_policy not in ("original_pairs", "bank_cover"):
        raise ValueError("Unknown DPO pairing policy")
    if pairing_policy == "bank_cover" and not cfg.variable_teacher_samples:
        raise ValueError("bank_cover requires an explicitly variable teacher-image bank")
    train = training_rows(rows, *split_quotas(source, selection),
        min_images=cfg.min_teacher_samples if pairing_policy == "bank_cover" else 2,
        max_images=cfg.teacher_samples if pairing_policy == "bank_cover" else 2)
    if (source / "train-prompts.jsonl").exists():
        from .config import read_prompts
        if read_prompts(source / "train-prompts.jsonl") != [row["prompt"] for row in train]:
            raise ValueError("Source training prompt order differs from comparison manifest")
    for row in rows:
        for name, expected in zip(row["images"], row["image_sha256"]):
            if sha(image_path(source, name)) != expected:
                raise ValueError("Cached source image hash mismatch")
    expected_protocol = protocol(cfg, [row["prompt"] for row in train])
    if read_json(source / "protocol.json") != expected_protocol:
        raise ValueError("Source geometry protocol mismatch")
    pins = {(entry["model"], entry["revision"]) for entry in read_json(source / "prepared-models.json")}
    required = {(cfg.student_model, cfg.student_revision), (cfg.pickscore_model, cfg.pickscore_revision),
                (cfg.pickscore_processor, cfg.processor_revision)}
    if not required.issubset(pins):
        raise ValueError("Prepared model pins differ from source config")
    return cfg, rows, hashes


def preference_winner(scores, tie_tolerance=0.0):
    positive(tie_tolerance, "tie_tolerance", allow_zero=True)
    if len(scores) != 2 or any(not math.isfinite(float(score)) for score in scores):
        raise FloatingPointError("Expected two finite PickScore values")
    margin = float(scores[0]) - float(scores[1])
    return None if abs(margin) <= tie_tolerance else 0 if margin > 0 else 1


def cached_preferences(rows, bank, geometry, expected_protocol, tie_tolerance=0.0):
    """Read only training scores; held-out scores never define preferences."""
    import torch
    mask = torch.tensor([row["split"] == "train" for row in rows], dtype=torch.bool)
    if geometry["protocol"] != expected_protocol or geometry["protocol_hash"] != fingerprint(expected_protocol):
        raise ValueError("Cached geometry protocol mismatch")
    if bank["scores"].shape != (len(rows), 2) or bank["train_mask"].dtype != torch.bool or not torch.equal(bank["train_mask"], mask):
        raise ValueError("Cached score rows or training split mask mismatch")
    scores = bank["scores"][mask]
    if not torch.equal(scores, geometry["teacher_scores"]):
        raise ValueError("Training scores differ between frozen source banks")
    records = []
    for row, pair_scores in zip((row for row in rows if row["split"] == "train"), scores.tolist()):
        winner = preference_winner(pair_scores, tie_tolerance)
        records.append({"prompt_id": row["prompt_id"], "scores": pair_scores, "winner": winner,
                        "margin": float(pair_scores[0] - pair_scores[1]),
                        "preference_source": "frozen-PickScore-tensor-cache; AI feedback, not human labels"})
    if not any(record["winner"] is not None for record in records):
        raise ValueError("Every training pair is tied; no DPO preferences available")
    return records


def bank_cover_indices(scores, *, seed, prompt_id, tie_tolerance=0.0, retries=256):
    """Seeded adjacent pairs cover every image; odd banks repeat one image.

    Ties trigger deterministic reshuffles, never dropped images/prompts. The
    bounded retry policy can reject a feasible but difficult tie pattern; its
    error explicitly makes no claim that a strict cover is impossible.
    """
    positive(tie_tolerance, "tie_tolerance", allow_zero=True)
    positive(retries, "retries", integer=True)
    if len(scores) < 2 or any(not math.isfinite(float(score)) for score in scores):
        raise FloatingPointError("A bank cover requires at least two finite training scores")
    encoded = f"{seed}:dpo-bank-cover-v1:{prompt_id}".encode()
    rng = random.Random(int.from_bytes(hashlib.sha256(encoded).digest(), "big"))
    for attempt in range(retries):
        order = list(range(len(scores)))
        rng.shuffle(order)
        pairs = [order[i:i + 2] for i in range(0, len(order) - 1, 2)]
        if len(order) % 2:
            pairs.append([order[-1], order[0]])
        if all(preference_winner([scores[a], scores[b]], tie_tolerance) is not None for a, b in pairs):
            return pairs, attempt
    raise ValueError(f"Prompt {prompt_id}: no complete strict bank cover found after {retries} "
                     "deterministic tie retries; no images or prompts were silently dropped. "
                     "Inspect its PickScore ties before choosing a new pairing policy.")


def cached_bank_preferences(rows, bank, geometry, expected_protocol, *, seed, tie_tolerance=0.0):
    """Pair only real SDXL training images, labeled by their frozen scores."""
    import torch
    from .teacher_bank import counts
    mask = torch.tensor([row["split"] == "train" for row in rows], dtype=torch.bool)
    if geometry["protocol"] != expected_protocol or geometry["protocol_hash"] != fingerprint(expected_protocol):
        raise ValueError("Cached geometry protocol mismatch")
    if not torch.equal(bank.get("train_mask", torch.empty(0)), mask):
        raise ValueError("Cached score training split mask mismatch")
    observed = counts(bank, required=True)
    expected = torch.tensor([len(row["images"]) for row in rows], dtype=torch.long)
    if not torch.equal(observed, expected):
        raise ValueError("Cached teacher counts differ from the selected image manifest")
    scores = bank["scores"]
    if scores.shape != bank["features"].shape[:2] or len(scores) != len(rows):
        raise ValueError("Cached score capacity or row count mismatch")
    if not torch.equal(scores[mask], geometry["teacher_scores"]):
        raise ValueError("Training scores differ between frozen source banks")
    training_counts = counts(geometry, feature_key="teacher_features", required=True)
    if not torch.equal(training_counts, observed[mask]):
        raise ValueError("Training teacher counts differ between frozen source banks")
    records = []
    for row in rows:
        if row["split"] != "train":
            continue  # Do not read any development scores or preference labels.
        values = scores[row["prompt_id"], :len(row["images"])].tolist()
        pairs, retry = bank_cover_indices(values, seed=seed, prompt_id=row["prompt_id"],
                                          tie_tolerance=tie_tolerance)
        for pair_index, indices in enumerate(pairs):
            pair_scores = [values[index] for index in indices]
            records.append({"prompt_id": row["prompt_id"], "pair_index": pair_index,
                "image_indices": indices, "image_sha256": [row["image_sha256"][i] for i in indices],
                "scores": pair_scores, "winner": preference_winner(pair_scores, tie_tolerance),
                "margin": float(pair_scores[0] - pair_scores[1]), "pairing_retry": retry,
                "preference_source": "frozen-PickScore-tensor-cache; AI feedback, not human labels"})
    preference_groups(records, rows, "bank_cover")
    return records


def preference_groups(preferences, rows, pairing_policy="original_pairs"):
    """Return immutable source-prompt order, never a pair-count-weighted sampler."""
    if pairing_policy == "original_pairs":
        return [[pref] for pref in preferences if pref["winner"] is not None]
    if pairing_policy != "bank_cover":
        raise ValueError("Unknown DPO pairing policy")
    grouped = {row["prompt_id"]: [] for row in rows if row["split"] == "train"}
    for pref in preferences:
        if pref.get("prompt_id") not in grouped or type(pref.get("winner")) is not int or pref["winner"] not in (0, 1):
            raise ValueError("Bank-cover preferences must be strict, training-only pairs")
        grouped[pref["prompt_id"]].append(pref)
    for row in rows:
        if row["split"] != "train":
            continue
        group, size = grouped[row["prompt_id"]], len(row["images"])
        if len(group) != (size + 1) // 2 or [p.get("pair_index") for p in group] != list(range(len(group))):
            raise ValueError("Every training prompt needs a complete ordered bank cover")
        used = Counter()
        unique_pairs = set()
        for pref in group:
            indices = pref.get("image_indices", [])
            if (len(indices) != 2 or any(type(i) is not int or not 0 <= i < size for i in indices)
                    or indices[0] == indices[1]):
                raise ValueError("Bank-cover pair indices are invalid")
            if pref.get("image_sha256") != [row["image_sha256"][i] for i in indices]:
                raise ValueError("Bank-cover image identity changed")
            unique_pairs.add(tuple(sorted(indices)))
            used.update(indices)
        if (set(used) != set(range(size)) or len(unique_pairs) != len(group)
                or sorted(used.values()) != [1] * (size - size % 2) + ([2] if size % 2 else [])):
            raise ValueError("Bank-cover pairs must cover every image exactly once, plus one odd-bank repeat")
    return list(grouped.values())


def bank_cover_summary(preferences, rows, seed):
    groups = preference_groups(preferences, rows, "bank_cover")
    sizes = [len(row["images"]) for row in rows if row["split"] == "train"]
    return {"policy": "bank_cover", "scheme": "sha256-seeded-python-shuffle-adjacent-v1",
        "seed": seed, "train_prompts": len(groups), "pairs": len(preferences),
        "unique_training_images": sum(sizes), "pair_image_appearances": 2 * len(preferences),
        "odd_prompt_repeat_appearances": sum(size % 2 for size in sizes),
        "teacher_image_count_histogram": {str(k): v for k, v in sorted(Counter(sizes).items())},
        "pairs_per_prompt_histogram": {str(k): v for k, v in sorted(Counter(map(len, groups)).items())},
        "prompts_requiring_tie_retry": sum(group[0]["pairing_retry"] > 0 for group in groups),
        "maximum_tie_retries": max((group[0]["pairing_retry"] for group in groups), default=0),
        "original_student_anchors_used": False, "heldout_used_for_labels": False,
        "loss_weighting": "mean over pairs within each prompt, then mean over accumulated prompts"}


def prompt_pair_weight(pair_count, accumulation_steps):
    """One prompt has the same total gradient weight regardless of bank size."""
    positive(pair_count, "pair_count", integer=True)
    positive(accumulation_steps, "accumulation_steps", integer=True)
    return 1.0 / (pair_count * accumulation_steps)


class BoundedCache:
    """Small CPU-only LRU; deterministic frozen encodings need no saved state."""
    def __init__(self, capacity):
        positive(capacity, "cache capacity", integer=True)
        self.capacity, self.values = capacity, OrderedDict()

    def get(self, key, load):
        if key in self.values:
            self.values.move_to_end(key)
            return self.values[key]
        value = load()
        self.values[key] = value
        if len(self.values) > self.capacity:
            self.values.popitem(last=False)
        return value


def human_preferences(rows):
    """Read only selected training winners; held-out labels are never inspected."""
    records = []
    for row in rows:
        if row["split"] != "train":
            continue
        winner = row.get("winner")
        if type(winner) is not int or winner not in (0, 1):
            raise ValueError("Human preference mode requires an explicit non-tied 0/1 training winner")
        records.append({"prompt_id": row["prompt_id"], "winner": winner,
                        "preference_source": "cached comparison winner label; public human feedback"})
    if not records:
        raise ValueError("No training preferences available")
    return records


def source_hashes_match(actual, expected, schema_version):
    # Historical records were made before request/prompt-list hashes were added.
    # Never downgrade verification for new records.
    if schema_version == 1:
        return all(actual.get(name) == value for name, value in expected.items())
    return actual == expected


def prepare(source, output, *, learning_rate=1e-5, updates=1000, beta=5000.0,
            accumulation_steps=1, tie_tolerance=0.0, preference_source="pickscore",
            checkpoint_every=None, pairing_policy="original_pairs", resume=False):
    for name, value in (("learning_rate", learning_rate), ("beta", beta)):
        positive(value, name)
    for name, value in (("updates", updates), ("accumulation_steps", accumulation_steps)):
        positive(value, name, integer=True)
    positive(tie_tolerance, "tie_tolerance", allow_zero=True)
    if preference_source not in ("pickscore", "human"):
        raise ValueError("preference_source must be pickscore or human")
    if pairing_policy not in ("original_pairs", "bank_cover"):
        raise ValueError("pairing_policy must be original_pairs or bank_cover")
    if pairing_policy == "bank_cover" and preference_source != "pickscore":
        raise ValueError("bank_cover uses frozen PickScore labels; original human pair labels cannot label invented pairs")
    if preference_source == "human" and tie_tolerance:
        raise ValueError("PickScore tie_tolerance does not apply to human labels")
    if checkpoint_every is not None:
        positive(checkpoint_every, "checkpoint_every", integer=True)
    source, output = Path(source).resolve(), Path(output).resolve()
    if output == source or output.is_relative_to(source) or source.is_relative_to(output):
        raise ValueError("DPO output and source run must be separate directories")
    cfg, rows, hashes = validate_source(source, pairing_policy)
    if preference_source == "pickscore":
        import torch
        bank = torch.load(source / "comparison-features.pt", map_location="cpu", weights_only=True)
        geometry = torch.load(source / "geometry.pt", map_location="cpu", weights_only=True)
        expected_protocol = protocol(cfg, [r["prompt"] for r in rows if r["split"] == "train"])
        if pairing_policy == "bank_cover":
            preferences = cached_bank_preferences(rows, bank, geometry, expected_protocol,
                                                  seed=cfg.seed, tie_tolerance=tie_tolerance)
        else:
            preferences = cached_preferences(rows, bank, geometry, expected_protocol, tie_tolerance)
    else:
        selection = read_json(source / "data/selection.json")
        if selection.get("request", {}).get("dataset") == "local manifest":
            raise ValueError("Cannot claim local manifest labels are human feedback; use a public labeled source")
        preferences = human_preferences(rows)
    legacy = output.exists() and resume and (output / "dpo-config.json").is_file() and read_json(output / "dpo-config.json").get("schema_version") == 1
    if legacy and (preference_source != "pickscore" or checkpoint_every not in (None, updates) or pairing_policy != "original_pairs"):
        raise ValueError("Historical DPO runs retain PickScore labels and final-only checkpoints; choose a new output")
    cfg.output = str(output)
    # DPO trains at sampled noise timesteps and uses its adapter throughout generation.
    cfg.lora_active_steps = None
    cfg.prompts = str(source / "train-prompts.jsonl")
    cfg.learning_rate, cfg.updates = learning_rate, updates
    cfg.accumulation_steps = accumulation_steps
    cfg.checkpoint_every = updates if legacy or checkpoint_every is None else checkpoint_every
    content = "".join(json.dumps(record, allow_nan=False) + "\n" for record in preferences)
    record = dict(schema_version=1, method="Diffusion-DPO with PickScore AI feedback", source_run=str(source),
                  source_files=hashes, config=cfg.to_dict(), beta=beta, tie_tolerance=tie_tolerance,
                  train_pairs=sum(r["split"] == "train" for r in rows), heldout_pairs=sum(r["split"] == "heldout" for r in rows), eligible_pairs=sum(p["winner"] is not None for p in preferences),
                  tied_pairs=sum(p["winner"] is None for p in preferences),
                  preferences_sha256=hashlib.sha256(content.encode()).hexdigest(),
                  objective="-logsigmoid(-0.5*beta*((MSE_w-MSE_l)-(MSE_ref_w-MSE_ref_l))); mean epsilon MSE",
                  label_source="Training slices of verified frozen PickScore tensor-score banks; no human labels used",
                  preprocessing="RGB/EXIF; bilinear-antialias shorter-edge resize256 + center crop; normalize[-1,1]",
                  latent_sampling="Frozen float32 VAE posterior sample, independent per image; shared forward epsilon and timestep per pair",
                  optimizer="AdamW, weight_decay=0, constant learning rate; one pair/microbatch",
                  reference="Original pinned SD1.5 with adapters disabled; no SFT/OT adapter initialization",
                  loss_exclusions=["OT transport", "subspace", "preservation penalty", "CFG during denoising training"],
                  checkpoint_policy="Final adapter only; pre-final interruption restarts from base and archives logs",
                  sources=[PAPER, IMPLEMENTATION])
    if not legacy:
        record.update(schema_version=2, preference_source=preference_source,
                      prompt_sampling=cfg.prompt_sampling,
                      checkpoint_policy="Periodic immutable adapters plus optimizer/scaler/RNG/prompt state; exact-state resume",
                      preprocessing=f"RGB/EXIF; bilinear-antialias shorter-edge resize{cfg.student_resolution} + center crop; normalize[-1,1]",
                      pairing="Identical source training pairs; held-out comparisons excluded from preferences and optimizer updates")
        if preference_source == "human":
            record.update(method="Diffusion-DPO with public human preferences",
                          label_source="Human winner labels from the hash-verified cached public training manifest")
        if pairing_policy == "bank_cover":
            summary = bank_cover_summary(preferences, rows, cfg.seed)
            record.update(schema_version=3, pairing_policy=pairing_policy, pairing_summary=summary,
                train_prompts=summary["train_prompts"], heldout_prompts=sum(r["split"] == "heldout" for r in rows),
                train_pairs=len(preferences), unique_training_images=summary["unique_training_images"],
                image_appearances=summary["pair_image_appearances"],
                repeated_image_appearances=summary["odd_prompt_repeat_appearances"],
                pairing="Seeded image-disjoint adjacent pairs per training prompt; odd banks repeat one image; strict score ties retry deterministically",
                optimizer="AdamW, weight_decay=0, constant learning rate; all pairs per sampled prompt; equal prompt weighting",
                posterior_cache="Bounded CPU LRU of 512 per-image frozen VAE posterior statistics and 64 prompt conditionings; no persistent GPU cache",
                loss_weighting=summary["loss_weighting"],
                score_image_policy=getattr(cfg, "teacher_image_policy", "native"),
                heldout_pairs_note="Historical compatibility field counts source heldout prompt rows; no heldout preference pairs are constructed")
    else:
        previous_hashes = read_json(output / "dpo-config.json")["source_files"]
        if not source_hashes_match(hashes, previous_hashes, 1):
            raise ValueError("Prepared source data changed")
        record["source_files"] = previous_hashes
    if output.exists():
        if not resume or not (output / "dpo-config.json").is_file():
            raise ValueError("Output exists; use --resume with the identical prepared settings or choose a fresh directory")
        previous = read_json(output / "dpo-config.json")
        previous['config'] = Config(**previous['config']).to_dict()
        if previous != record or sha(output / "preferences.jsonl") != record["preferences_sha256"]:
            raise ValueError("Prepared DPO settings/preferences changed; choose a fresh output")
        return record
    output.mkdir(parents=True)
    write_json(output / "dpo-config.json", record)
    write_json(output / "resolved-config.json", cfg.to_dict())
    atomic_text(output / "preferences.jsonl", content)
    write_json(output / "preference-provenance.json", {
        "label_source": record["label_source"], "source_files": hashes,
        "training_prompt_ids": list(dict.fromkeys(p["prompt_id"] for p in preferences)),
        "heldout_used_for_labels": False, "eligible_pairs": record["eligible_pairs"],
        "ties_excluded": record["tied_pairs"], "tie_tolerance": tie_tolerance,
        "pickscore_model": cfg.pickscore_model, "pickscore_revision": cfg.pickscore_revision,
        "processor_revision": cfg.processor_revision,
        "preference_source": preference_source,
        "preprocess": ("torch-bicubic-antialias-center-crop-float32-v1" if preference_source == "pickscore" else None),
        "preferences_sha256": record["preferences_sha256"],
        **({"pairing_policy": pairing_policy, "pairing_summary": record["pairing_summary"],
            "score_image_policy": record["score_image_policy"]} if pairing_policy == "bank_cover" else {}),
    })
    write_json(output / "status.json", {"status": "prepared", "stage": "dpo-train"})
    atomic_text(output / "prepare.complete", "")
    return record


def diffusion_dpo_loss(model_mse, reference_mse, beta=5000.0):
    """Columns are winner, loser; reference is always a detached baseline."""
    import torch
    import torch.nn.functional as F
    positive(beta, "beta")
    if model_mse.ndim != 2 or model_mse.shape[1] != 2 or model_mse.shape != reference_mse.shape or not model_mse.shape[0]:
        raise ValueError("Expected matching nonempty [pairs, winner/loser] MSE tensors")
    current, reference = model_mse.float(), reference_mse.detach().float()
    if not torch.isfinite(current).all() or not torch.isfinite(reference).all():
        raise FloatingPointError("Non-finite epsilon denoising MSE")
    margin = (current[:, 0] - current[:, 1]) - (reference[:, 0] - reference[:, 1])
    logits = -0.5 * beta * margin
    loss = -F.logsigmoid(logits).mean()
    if not torch.isfinite(loss) or not torch.isfinite(logits).all():
        raise FloatingPointError("Non-finite unscaled DPO objective")
    return loss, logits


def require_finite_parameters(params):
    import torch
    if not torch.stack([torch.isfinite(parameter).all() for parameter in params]).all():
        raise FloatingPointError("Non-finite LoRA parameter after optimizer update; no checkpoint saved")


def paired_noise(latents, rng, num_train_timesteps):
    """Winner/loser share forward epsilon and timestep, as in official DPO."""
    import torch
    positive(num_train_timesteps, "num_train_timesteps", integer=True)
    if latents.ndim != 4 or latents.shape[0] != 2:
        raise ValueError("Expected one [winner, loser] latent pair")
    noise = torch.randn((1, *latents.shape[1:]), generator=rng, dtype=torch.float32)
    timestep = torch.randint(num_train_timesteps, (1,), generator=rng)
    return noise.repeat(2, 1, 1, 1).to(latents.device, latents.dtype), timestep.repeat(2).to(latents.device)


def denoising_errors(student, noisy, timesteps, conditioning, target, *, checkpointing=True):
    import torch
    from torch.utils.checkpoint import checkpoint

    def predict(x):
        amp = torch.autocast(x.device.type, dtype=student.dtype) if student.dtype != torch.float32 else nullcontext()
        with amp:
            return student.pipe.unet(x, timesteps, encoder_hidden_states=conditioning, return_dict=False)[0]

    # Reference completes before building the policy graph, so adapter switching
    # cannot alter checkpoint replay. Both calls receive the exact same inputs.
    with torch.no_grad(), student.original():
        reference = predict(noisy).float()
    current = checkpoint(predict, noisy, use_reentrant=False) if checkpointing else predict(noisy)
    dims = tuple(range(1, target.ndim))
    current_mse = (current.float() - target.float()).square().mean(dims)
    reference_mse = (reference - target.float()).square().mean(dims)
    return current_mse[None], reference_mse[None]


def image_tensor(path, resolution=None):
    from .image_preprocessing import image_tensor as shared_image_tensor
    return shared_image_tensor(path, resolution)


@contextmanager
def exclusive_run(root):
    import fcntl
    with (root / ".dpo.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError("Another process is using this DPO run") from error
        yield


def verify_checkpoint(directory, record, *, require_state=False):
    directory = Path(directory)
    saved = read_json(directory / "dpo-checkpoint.json")
    if saved["training_fingerprint"] != fingerprint(record) or saved["adapter_sha256"] != sha(directory / "pytorch_lora_weights.safetensors"):
        raise ValueError("Existing DPO checkpoint does not match prepared settings")
    if read_json(directory / "config.json") != record["config"]:
        raise ValueError("DPO checkpoint config mismatch")
    if type(saved.get("step")) is not int or directory.name != f'checkpoint-{saved["step"]:06d}':
        raise ValueError("DPO checkpoint directory and step disagree")
    if not 1 <= saved["step"] <= record["config"]["updates"]:
        raise ValueError("DPO checkpoint step is outside the planned update budget")
    if require_state:
        from .integrity import verify_receipt
        verify_receipt(directory, "checkpoint-integrity.json", required=(
            "training-state.pt", "config.json", "pytorch_lora_weights.safetensors"), allow_missing=False)
        common = read_json(directory / "checkpoint-integrity.json")
        if "step" in common and (type(common["step"]) is not int or common["step"] != saved["step"]):
            raise ValueError("DPO checkpoint receipts disagree about the update step")
        if saved.get("training_state_sha256") != sha(directory / "training-state.pt"):
            raise ValueError("DPO checkpoint training state changed")
    return saved


def final_checkpoint(root, record):
    directory = root / f'checkpoint-{record["config"]["updates"]:06d}'
    if not directory.exists():
        return None
    verify_checkpoint(directory, record, require_state=record.get("schema_version", 1) >= 2)
    return directory


def latest_training_checkpoint(root, record):
    directories = sorted(root.glob("checkpoint-*"))
    if not directories:
        return None
    directory = directories[-1]
    verify_checkpoint(directory, record, require_state=True)
    return directory


def capture_training_state(student, optimizer, scaler, rng, sampler, record, step):
    import torch
    from peft import get_peft_model_state_dict
    return {
        "adapter": {key: value.detach().cpu().clone() for key, value in get_peft_model_state_dict(student.pipe.unet).items()},
        "optimizer": optimizer.state_dict(), "scaler": scaler.state_dict(),
        "rng": rng.get_state(), "torch_rng": torch.get_rng_state(),
        "cuda_rng": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
        "step": step, "config": record["config"], "training_fingerprint": fingerprint(record),
        "prompt_sampling_state": sampler.checkpoint_metadata(step, record["config"]["accumulation_steps"]),
    }


def restore_training_state(state, student, optimizer, scaler, rng, sampler, record):
    import torch
    from peft import set_peft_model_state_dict
    if state["training_fingerprint"] != fingerprint(record) or state["config"] != record["config"]:
        raise ValueError("DPO resume state differs from immutable prepared settings")
    step = state["step"]
    if type(step) is not int or not 0 <= step <= record["config"]["updates"]:
        raise ValueError("DPO resume step is outside the planned update budget")
    sampler.validate_checkpoint(state.get("prompt_sampling_state"), step, record["config"]["accumulation_steps"])
    set_peft_model_state_dict(student.pipe.unet, state["adapter"], adapter_name="default")
    optimizer.load_state_dict(state["optimizer"])
    scaler.load_state_dict(state["scaler"])
    rng.set_state(state["rng"])
    torch.set_rng_state(state["torch_rng"])
    if state["cuda_rng"]:
        if not torch.cuda.is_available() or len(state["cuda_rng"]) != torch.cuda.device_count():
            raise ValueError("CUDA device count differs from saved DPO RNG state")
        torch.cuda.set_rng_state_all(state["cuda_rng"])
    return step


def save_checkpoint(student, root, record, step, training_state=None):
    import torch
    from diffusers import StableDiffusionPipeline
    from diffusers.utils import convert_state_dict_to_diffusers
    from peft import get_peft_model_state_dict
    destination = root / f'checkpoint-{step:06d}'
    temporary = Path(tempfile.mkdtemp(prefix=".dpo-checkpoint-", dir=root))
    try:
        state = {key: value.detach().cpu().clone() for key, value in get_peft_model_state_dict(student.pipe.unet).items()}
        if not state or any(not torch.isfinite(value).all() for value in state.values()):
            raise FloatingPointError("Cannot save an empty or non-finite LoRA adapter")
        StableDiffusionPipeline.save_lora_weights(str(temporary), unet_lora_layers=convert_state_dict_to_diffusers(state), safe_serialization=True)
        write_json(temporary / "config.json", record["config"])
        metadata = {"training_fingerprint": fingerprint(record), "step": step,
                    "adapter_sha256": sha(temporary / "pytorch_lora_weights.safetensors")}
        if training_state is not None:
            if training_state["step"] != step or training_state["training_fingerprint"] != fingerprint(record):
                raise ValueError("DPO state checkpoint step or prepared settings mismatch")
            torch.save(training_state, temporary / "training-state.pt")
            metadata.update(schema_version=2, training_state_sha256=sha(temporary / "training-state.pt"))
            write_json(temporary / "checkpoint-integrity.json", {
                "step": step,
                "geometry_sha256": record["source_files"]["geometry.pt"],
                "geometry_note": "Binds matched evaluation geometry; DPO training does not optimize a geometry loss",
                "sha256": {name: sha(temporary / name) for name in (
                    "pytorch_lora_weights.safetensors", "training-state.pt", "config.json")}})
        write_json(temporary / "dpo-checkpoint.json", metadata)
        temporary.rename(destination)
    except BaseException:
        shutil.rmtree(temporary)
        raise
    atomic_text(root / "latest-checkpoint.txt", str(destination) + "\n")
    return destination


def save_final(student, root, record):
    """Historical adapter-only export; new training uses save_checkpoint with state."""
    return save_checkpoint(student, root, record, record["config"]["updates"])


def reconcile_logs(root, step):
    """Keep diagnostics only through the checkpoint being resumed; archive extras."""
    for filename in ("train.jsonl", "amp-retries.jsonl"):
        path = root / filename
        if not path.exists():
            if filename == "train.jsonl" and step:
                raise ValueError("Training log is missing checkpointed updates")
            continue
        raw = path.read_text().splitlines(keepends=True)
        kept = []
        for line in raw:
            if not line.strip():
                continue
            try:
                value = json.loads(line)
            except json.JSONDecodeError:
                break  # interrupted final write is preserved in the archive
            if type(value.get("step")) is not int:
                raise ValueError("Training log is missing integer update labels")
            if value["step"] <= step:
                kept.append(line if line.endswith("\n") else line + "\n")
        if filename == "train.jsonl" and [json.loads(line)["step"] for line in kept] != list(range(1, step + 1)):
            raise ValueError("Training log does not contain every checkpointed update exactly once")
        content = "".join(kept)
        if content != "".join(raw):
            path.rename(root / f"{path.stem}-interrupted-{time.time_ns()}{path.suffix}")
            atomic_text(path, content)


def execution_stop_step(cfg, stop_after_updates):
    if stop_after_updates is None:
        return cfg.updates
    if type(stop_after_updates) is not int or not 1 <= stop_after_updates <= cfg.updates:
        raise ValueError("stop_after_updates must be a positive integer <= configured updates")
    return stop_after_updates


def train(output, *, resume=False, stop_after_updates=None):
    root = Path(output).resolve()
    record = read_json(root / "dpo-config.json")
    with exclusive_run(root):
        try:
            _train(root, record, resume=resume, stop_after_updates=stop_after_updates)
        except Exception as error:
            write_json(root / "status.json", {"status": "failed", "stage": "dpo-train", "error": str(error)})
            raise


def _train(root, record, *, resume, stop_after_updates=None):
    from .numerics import run_with_numerics
    cfg = Config(**record['config'])
    execution_stop_step(cfg, stop_after_updates)
    if record.get('schema_version', 1) == 1 and stop_after_updates is not None:
        raise ValueError('Historical final-only runs do not support bounded execution; prepare a new output')
    return run_with_numerics(cfg, 'dpo-train', _train_impl, root, record, resume=resume,
                             stop_after_updates=stop_after_updates)


def _train_impl(root, record, *, resume, stop_after_updates=None):
    for key in ("HF_HUB_OFFLINE", "HF_DATASETS_OFFLINE", "TRANSFORMERS_OFFLINE"):
        os.environ[key] = "1"
    cfg = Config(**record["config"])
    stop_step = execution_stop_step(cfg, stop_after_updates)
    schema = record.get("schema_version", 1)
    if schema not in (1, 2, 3):
        raise ValueError("Unsupported DPO preparation schema")
    if cfg.output != str(root) or Config(**read_json(root / "resolved-config.json")).to_dict() != cfg.to_dict():
        raise ValueError("Prepared DPO output/config mismatch")
    source = Path(record["source_run"])
    pairing_policy = record.get("pairing_policy", "original_pairs")
    if (schema == 3) != (pairing_policy == "bank_cover"):
        raise ValueError("DPO schema and pairing policy disagree")
    _, rows, hashes = validate_source(source, pairing_policy, expected_config=cfg)
    if not source_hashes_match(hashes, record["source_files"], schema) or sha(root / "preferences.jsonl") != record["preferences_sha256"]:
        raise ValueError("Prepared source data or preferences changed")
    completed = final_checkpoint(root, record)
    if completed is not None:
        if not resume:
            raise ValueError("Final DPO checkpoint already exists; use --resume to reuse it")
        atomic_text(root / "latest-checkpoint.txt", str(completed) + "\n")
        atomic_text(root / "train.complete", "")
        write_json(root / "status.json", {"status": "ready_for_evaluation", "stage": "dpo-train", "updates": cfg.updates})
        return
    checkpoint = latest_training_checkpoint(root, record) if schema >= 2 else None
    if not resume and (checkpoint is not None or (root / "train.jsonl").exists()):
        raise ValueError("DPO training already started; use --resume or a fresh output")
    if schema == 1:
        for filename in ("train.jsonl", "amp-retries.jsonl"):
            path = root / filename
            if path.exists():
                if not resume:
                    raise ValueError("Interrupted logs exist; --resume restarts from base because only final weights are saved")
                path.rename(root / f"{path.stem}-interrupted-{time.time_ns()}{path.suffix}")
                print("RESTART_FROM_BASE: archived interrupted log; no intermediate optimizer checkpoint exists", flush=True)
    import platform
    import torch
    from diffusers import DDPMScheduler
    from .models import StudentSampler, require_cuda
    from .precision import scaled_optimizer_update
    from .prompt_sampling import PromptSampler
    from .controlled_diagnostic import adapter_sha256
    from peft import get_peft_model_state_dict
    require_cuda(cfg)
    torch.manual_seed(cfg.seed)
    torch.cuda.manual_seed_all(cfg.seed)
    rng = torch.Generator(device="cpu").manual_seed(cfg.seed)
    student = StudentSampler(cfg, trainable=True)
    scheduler = DDPMScheduler.from_config(student.scheduler.config)
    if scheduler.config.prediction_type != "epsilon":
        raise ValueError("This matched SD1.5 baseline requires epsilon prediction")
    params = student.parameters()
    optimizer = torch.optim.AdamW(params, lr=cfg.learning_rate, weight_decay=0.0)
    scaler = torch.amp.GradScaler("cuda", enabled=cfg.precision == "fp16", init_scale=1.0)
    preferences = [p for p in read_rows(root / "preferences.jsonl") if p["winner"] is not None]
    if not preferences or len(preferences) != record["eligible_pairs"]:
        raise ValueError("Prepared eligible preference count mismatch")
    groups = preference_groups(preferences, rows, pairing_policy)
    if schema == 3 and len(groups) != record["train_prompts"]:
        raise ValueError("Prepared training prompt count mismatch")
    sampler = PromptSampler(len(groups), cfg.seed, cfg.prompt_sampling)
    start = 0
    if schema >= 2:
        initial_hash = adapter_sha256(get_peft_model_state_dict(student.pipe.unet))
        initial_path = root / "initial-training-state.pt"
        initial_receipt = root / "initialization.json"
        if initial_path.exists() or initial_receipt.exists():
            if not resume or not initial_path.is_file() or not initial_receipt.is_file():
                raise ValueError("Incomplete/existing DPO initialization; verify saved files or choose a fresh output")
            identity = read_json(initial_receipt)
            if identity["adapter_sha256"] != initial_hash or identity["training_fingerprint"] != fingerprint(record) or identity["training_state_sha256"] != sha(initial_path):
                raise ValueError("DPO initialization identity changed")
        else:
            state = capture_training_state(student, optimizer, scaler, rng, sampler, record, 0)
            temporary = initial_path.with_suffix(".tmp")
            torch.save(state, temporary)
            temporary.replace(initial_path)
            write_json(initial_receipt, {"adapter_sha256": initial_hash,
                "training_state_sha256": sha(initial_path), "training_fingerprint": fingerprint(record),
                "identity_scheme": "controlled-lora-tensors-v1", "seed": cfg.seed})
        if resume:
            state_path = checkpoint / "training-state.pt" if checkpoint else initial_path
            state = torch.load(state_path, map_location="cpu", weights_only=True)
            start = restore_training_state(state, student, optimizer, scaler, rng, sampler, record)
            reconcile_logs(root, start)
    execution = dict(configured_updates=cfg.updates, start_step=start,
                     stop_after_updates=stop_after_updates, execution_stop_step=stop_step)
    write_json(root / "train-execution.json", dict(execution, status="running"))
    if start >= stop_step:
        write_json(root / "train-execution.json", dict(execution, status="already_at_execution_limit", completed_updates=start))
        write_json(root / "status.json", {"status": "benchmark_complete", "stage": "dpo-train", "updates": start})
        return
    write_json(root / "train-config.json", cfg.to_dict())
    write_json(root / "trainable-parameters.json", {"count": sum(p.numel() for p in params),
                "names": [name for name, parameter in student.pipe.unet.named_parameters() if parameter.requires_grad]})
    write_json(root / "environment.json", {"python": platform.python_version(), "torch": torch.__version__,
                "cuda": torch.version.cuda, "precision": cfg.precision, "gradient_scaler_initial_scale": 1.0})
    write_json(root / "status.json", {"status": "running", "stage": "dpo-train"})
    # CPU caches contain frozen posterior statistics, not one fixed VAE sample.
    # Each optimizer microbatch samples a fresh posterior and diffusion noise.
    posterior_cache, conditioning_cache = BoundedCache(512), BoundedCache(64)

    def frozen_inputs(row, indices):
        index = row["prompt_id"]
        def encode(image_indices):
            pixels = torch.cat([image_tensor(image_path(source, row["images"][i]), cfg.student_resolution)
                                for i in image_indices])
            with torch.no_grad():
                posterior = student.pipe.vae.encode((pixels * 2 - 1).to("cuda")).latent_dist
                mean, std = posterior.mean.cpu(), posterior.std.cpu()
                if not torch.isfinite(mean).all() or not torch.isfinite(std).all():
                    raise FloatingPointError("Non-finite frozen VAE posterior")
                return mean, std

        def condition():
            with torch.no_grad():
                return student.conditioning(row["prompt"])[1:].cpu()

        if schema < 3:
            # Preserve the historical two-image VAE batch and RNG convention.
            mean, std = posterior_cache.get(index, lambda: encode([0, 1]))
        else:
            values = [posterior_cache.get((index, i), lambda i=i: encode([i])) for i in indices]
            mean = torch.cat([value[0] for value in values])
            std = torch.cat([value[1] for value in values])
        conditioning = conditioning_cache.get(index, condition)
        return mean, std, conditioning

    for step in range(start, stop_step):
        started = time.monotonic()
        torch.cuda.reset_peak_memory_stats()

        def backward():
            totals = {key: 0.0 for key in ("loss", "logit", "winner_mse", "loser_mse", "reference_winner_mse", "reference_loser_mse", "implicit_accuracy")}
            ids, sampled_times, pairs_per_prompt, images_per_prompt = [], [], [], []
            for microbatch in range(cfg.accumulation_steps):
                draw = step * cfg.accumulation_steps + microbatch
                group = groups[sampler.draw(draw, rng)]
                row = rows[group[0]["prompt_id"]]
                if row["split"] != "train":
                    raise ValueError("Held-out comparison cannot enter DPO training")
                for pref in group:
                    mean, std, conditioning = frozen_inputs(row, pref.get("image_indices", [0, 1]))
                    posterior_noise = torch.randn(mean.shape, generator=rng)
                    latent = (mean + std * posterior_noise) * student.pipe.vae.config.scaling_factor
                    order = [pref["winner"], 1 - pref["winner"]]
                    latent = latent[order].to("cuda", student.dtype)
                    noise, timesteps = paired_noise(latent, rng, scheduler.config.num_train_timesteps)
                    noisy = scheduler.add_noise(latent, noise, timesteps)
                    current, reference = denoising_errors(student, noisy, timesteps,
                        conditioning.to("cuda").repeat(2, 1, 1), noise, checkpointing=cfg.activation_checkpointing)
                    loss, logits = diffusion_dpo_loss(current, reference, record["beta"])
                    weighted_loss = (loss * prompt_pair_weight(len(group), cfg.accumulation_steps)
                                     if schema == 3 else loss / cfg.accumulation_steps)
                    scaler.scale(weighted_loss).backward()
                    values = {"loss": loss, "logit": logits.mean(), "winner_mse": current[0, 0], "loser_mse": current[0, 1],
                              "reference_winner_mse": reference[0, 0], "reference_loser_mse": reference[0, 1],
                              "implicit_accuracy": ((logits > 0).float() + 0.5 * (logits == 0).float()).mean()}
                    for key, value in values.items():
                        totals[key] += float(value.detach()) / (len(group) * cfg.accumulation_steps)
                    sampled_times.append(int(timesteps[0]))
                ids.append(row["prompt_id"])
                pairs_per_prompt.append(len(group))
                images_per_prompt.append(len(row["images"]))
            return {**totals, "prompt_ids": ids, "timesteps": sampled_times,
                    "pair_counts": pairs_per_prompt, "teacher_image_counts": images_per_prompt,
                    "pairs_processed": sum(pairs_per_prompt),
                    "unique_image_visits": sum(images_per_prompt),
                    "image_appearances": 2 * sum(pairs_per_prompt)}

        def retry(event, result):
            item = {"step": step + 1, **result, **event}
            append(root / "amp-retries.jsonl", item)
            print("AMP_RETRY " + json.dumps(item), flush=True)

        result, grad_norm = scaled_optimizer_update(backward, params, optimizer, scaler, rng, cfg.max_grad_norm, on_retry=retry)
        require_finite_parameters(params)
        torch.cuda.synchronize()
        result = {"step": step + 1, **result, "grad_norm": float(grad_norm), "learning_rate": cfg.learning_rate,
                  "beta": record["beta"], "loss_scale": float(scaler.get_scale()),
                  "prompt_sampling": sampler.update_metadata(step, cfg.accumulation_steps),
                  "step_seconds": time.monotonic() - started, "peak_cuda_gib": torch.cuda.max_memory_allocated() / 2**30}
        append(root / "train.jsonl", result)
        print(json.dumps(result), flush=True)
        if schema >= 2 and ((step + 1) % cfg.checkpoint_every == 0 or step + 1 == stop_step):
            state = capture_training_state(student, optimizer, scaler, rng, sampler, record, step + 1)
            save_checkpoint(student, root, record, step + 1, state)
    _, _, final_hashes = validate_source(source, pairing_policy, expected_config=cfg)
    if not source_hashes_match(final_hashes, record["source_files"], schema):
        raise ValueError("Source inputs changed during training; refusing to save final checkpoint")
    write_json(root / "train-execution.json", dict(execution, status="complete", completed_updates=stop_step))
    if stop_step < cfg.updates:
        write_json(root / "status.json", {"status": "benchmark_complete", "stage": "dpo-train", "updates": stop_step,
                   "configured_updates": cfg.updates, "resume": "Use train --resume with the same prepared settings"})
        return
    destination = final_checkpoint(root, record) if schema >= 2 else save_final(student, root, record)
    atomic_text(root / "latest-checkpoint.txt", str(destination) + "\n")
    atomic_text(root / "train.complete", "")
    write_json(root / "status.json", {"status": "ready_for_evaluation", "stage": "dpo-train", "updates": cfg.updates})


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    prep = sub.add_parser("prepare", help="CPU: validate source and derive explicit training-only preferences; no downloads/copies")
    prep.add_argument("--source", type=Path, required=True)
    prep.add_argument("--output", type=Path, required=True)
    prep.add_argument("--learning-rate", type=float, default=1e-5)
    prep.add_argument("--updates", type=int, default=1000)
    prep.add_argument("--beta", type=float, default=5000.0, help="Official mean-MSE convention; logit uses -0.5*beta")
    prep.add_argument("--accumulation-steps", type=int, default=1)
    prep.add_argument("--tie-tolerance", type=float, default=0.0, help="Exclude training ties within this absolute PickScore margin")
    prep.add_argument("--preference-source", choices=("pickscore", "human"), default="pickscore")
    prep.add_argument("--pairing-policy", choices=("original_pairs", "bank_cover"), default="original_pairs",
                      help="Original two-image comparisons, or a strict training-image cover within each variable prompt bank")
    prep.add_argument("--checkpoint-every", type=int, default=None, help="Successful updates per resumable checkpoint; defaults to final update")
    prep.add_argument("--resume", action="store_true", help="Accept only identical already-prepared settings")
    run = sub.add_parser("train", help="Offline GPU training with periodic exact-state checkpoints")
    run.add_argument("--output", type=Path, required=True)
    run.add_argument("--resume", action="store_true", help="Resume saved optimizer/RNG state; historical schema1 retains restart-from-base behavior")
    run.add_argument("--stop-after-updates", type=int, help="Absolute execution boundary without changing the configured budget")
    args = vars(parser.parse_args())
    command = args.pop("command")
    if command == "prepare":
        record = prepare(**args)
        print(json.dumps({"status": "prepared", "eligible_pairs": record["eligible_pairs"], "tied_pairs": record["tied_pairs"]}))
    else:
        train(**args)


if __name__ == "__main__":
    main()
