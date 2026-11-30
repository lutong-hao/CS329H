"""Matched SD1.5 LoRA Diffusion-DPO with explicit PickScore AI preferences.

CPU preparation reuses verified training-only scores from the original tensor
scorer. GPU training is offline and never uses held-out preferences. The loss
uses the official implementation's mean epsilon-MSE convention and -beta/2
scaling: https://github.com/SalesforceAIResearch/DiffusionDPO/blob/main/train.py
Paper: https://arxiv.org/abs/2311.12908

Only a final adapter is saved. With --resume, an interrupted pre-final run starts
again from the original seed/settings; GPU execution need not be bitwise equal.
Interrupted logs are retained separately.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager, nullcontext
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import tempfile
import time
import unicodedata

from .config import Config, fingerprint, protocol

PAPER = "https://arxiv.org/abs/2311.12908"
IMPLEMENTATION = "https://github.com/SalesforceAIResearch/DiffusionDPO/blob/main/train.py"
SOURCE_FILES = ("resolved-config.json", "data/comparisons.jsonl", "data/selection.json",
                "prepared-models.json", "geometry.pt", "comparison-features.pt", "protocol.json")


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


def training_rows(rows, expected_train=500, expected_heldout=50):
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
        if len(row.get("images", [])) != 2 or len(row.get("image_sha256", [])) != 2:
            raise ValueError("Each comparison must contain exactly two hashed images")
        if row["images"][0] == row["images"][1] or row["image_sha256"][0] == row["image_sha256"][1]:
            raise ValueError("Duplicate image in a comparison")
        if image_hashes.intersection(row["image_sha256"]):
            raise ValueError("Duplicate image or train/heldout image overlap")
        image_hashes.update(row["image_sha256"])
    if counts != {"train": expected_train, "heldout": expected_heldout}:
        raise ValueError(f"Expected {expected_train} train/{expected_heldout} heldout comparisons, got {counts}")
    return [row for row in rows if row["split"] == "train"]


def image_path(source, name):
    relative = Path(name)
    if relative.is_absolute() or ".." in relative.parts:
        raise ValueError("Cached image path must stay inside source/data")
    data_root = (Path(source) / "data").resolve()
    path = (data_root / relative).resolve()
    if not path.is_relative_to(data_root) or not path.is_file():
        raise ValueError("Cached image is missing or escapes source/data")
    return path


def validate_source(source):
    source = Path(source).resolve()
    cfg = Config.load(source / "resolved-config.json")
    for name in ("student_revision", "pickscore_revision", "processor_revision"):
        if not re.fullmatch(r"[0-9a-f]{40}", getattr(cfg, name)):
            raise ValueError(f"Source {name} must be a pinned model commit")
    if (cfg.student_resolution, cfg.student_steps, cfg.student_guidance, cfg.lora_rank) != (256, 10, 7.5, 8):
        raise ValueError("Matched baseline requires source resolution256/DDIM10/CFG7.5/rank8")
    hashes = {name: sha(source / name) for name in SOURCE_FILES}
    if hashes["data/comparisons.jsonl"] != cfg.comparison_manifest_sha256:
        raise ValueError("Source comparison manifest differs from resolved config")
    selection = read_json(source / "data/selection.json")
    if selection["manifest_sha256"] != cfg.comparison_manifest_sha256:
        raise ValueError("Source selection manifest hash mismatch")
    rows = read_rows(source / "data/comparisons.jsonl")
    train = training_rows(rows)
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


def prepare(source, output, *, learning_rate=1e-5, updates=1000, beta=5000.0,
            accumulation_steps=1, tie_tolerance=0.0, resume=False):
    for name, value in (("learning_rate", learning_rate), ("beta", beta)):
        positive(value, name)
    for name, value in (("updates", updates), ("accumulation_steps", accumulation_steps)):
        positive(value, name, integer=True)
    positive(tie_tolerance, "tie_tolerance", allow_zero=True)
    source, output = Path(source).resolve(), Path(output).resolve()
    if output == source or output.is_relative_to(source) or source.is_relative_to(output):
        raise ValueError("DPO output and source run must be separate directories")
    cfg, rows, hashes = validate_source(source)
    import torch
    bank = torch.load(source / "comparison-features.pt", map_location="cpu", weights_only=True)
    geometry = torch.load(source / "geometry.pt", map_location="cpu", weights_only=True)
    preferences = cached_preferences(rows, bank, geometry,
                                    protocol(cfg, [r["prompt"] for r in rows if r["split"] == "train"]),
                                    tie_tolerance)
    cfg.output = str(output)
    cfg.prompts = str(source / "train-prompts.jsonl")
    cfg.learning_rate, cfg.updates = learning_rate, updates
    cfg.accumulation_steps, cfg.checkpoint_every = accumulation_steps, updates
    content = "".join(json.dumps(record, allow_nan=False) + "\n" for record in preferences)
    record = dict(schema_version=1, method="Diffusion-DPO with PickScore AI feedback", source_run=str(source),
                  source_files=hashes, config=cfg.to_dict(), beta=beta, tie_tolerance=tie_tolerance,
                  train_pairs=500, heldout_pairs=50, eligible_pairs=sum(p["winner"] is not None for p in preferences),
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
    if output.exists():
        if not resume or not (output / "dpo-config.json").is_file():
            raise ValueError("Output exists; use --resume with the identical prepared settings or choose a fresh directory")
        if read_json(output / "dpo-config.json") != record or sha(output / "preferences.jsonl") != record["preferences_sha256"]:
            raise ValueError("Prepared DPO settings/preferences changed; choose a fresh output")
        return record
    output.mkdir(parents=True)
    write_json(output / "dpo-config.json", record)
    write_json(output / "resolved-config.json", cfg.to_dict())
    atomic_text(output / "preferences.jsonl", content)
    write_json(output / "preference-provenance.json", {
        "label_source": record["label_source"], "source_files": hashes,
        "training_prompt_ids": [p["prompt_id"] for p in preferences],
        "heldout_used_for_labels": False, "eligible_pairs": record["eligible_pairs"],
        "ties_excluded": record["tied_pairs"], "tie_tolerance": tie_tolerance,
        "pickscore_model": cfg.pickscore_model, "pickscore_revision": cfg.pickscore_revision,
        "processor_revision": cfg.processor_revision,
        "preprocess": "torch-bicubic-antialias-center-crop-float32-v1",
        "preferences_sha256": record["preferences_sha256"],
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
    import numpy as np
    import torch
    import torch.nn.functional as F
    from PIL import Image, ImageOps
    with Image.open(path) as image:
        pixels = np.asarray(ImageOps.exif_transpose(image).convert("RGB")).copy()
    tensor = torch.from_numpy(pixels).permute(2, 0, 1)[None].float() / 255
    if resolution is not None:
        height, width = tensor.shape[-2:]
        size = (resolution, int(resolution * width / height)) if height <= width else (int(resolution * height / width), resolution)
        tensor = F.interpolate(tensor, size=size, mode="bilinear", align_corners=False, antialias=True)
        top, left = (size[0] - resolution) // 2, (size[1] - resolution) // 2
        tensor = tensor[:, :, top:top + resolution, left:left + resolution]
    return tensor


@contextmanager
def exclusive_run(root):
    import fcntl
    with (root / ".dpo.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError("Another process is using this DPO run") from error
        yield


def final_checkpoint(root, record):
    directory = root / f'checkpoint-{record["config"]["updates"]:06d}'
    if not directory.exists():
        return None
    saved = read_json(directory / "dpo-checkpoint.json")
    if saved["training_fingerprint"] != fingerprint(record) or saved["adapter_sha256"] != sha(directory / "pytorch_lora_weights.safetensors"):
        raise ValueError("Existing final DPO checkpoint does not match prepared settings")
    if read_json(directory / "config.json") != record["config"]:
        raise ValueError("Final checkpoint config mismatch")
    return directory


def save_final(student, root, record):
    import torch
    from diffusers import StableDiffusionPipeline
    from diffusers.utils import convert_state_dict_to_diffusers
    from peft import get_peft_model_state_dict
    destination = root / f'checkpoint-{record["config"]["updates"]:06d}'
    temporary = Path(tempfile.mkdtemp(prefix=".dpo-checkpoint-", dir=root))
    try:
        state = {key: value.detach().cpu().clone() for key, value in get_peft_model_state_dict(student.pipe.unet).items()}
        if not state or any(not torch.isfinite(value).all() for value in state.values()):
            raise FloatingPointError("Cannot save an empty or non-finite LoRA adapter")
        StableDiffusionPipeline.save_lora_weights(str(temporary), unet_lora_layers=convert_state_dict_to_diffusers(state), safe_serialization=True)
        write_json(temporary / "config.json", record["config"])
        write_json(temporary / "dpo-checkpoint.json", {
            "training_fingerprint": fingerprint(record), "step": record["config"]["updates"],
            "adapter_sha256": sha(temporary / "pytorch_lora_weights.safetensors"),
        })
        temporary.rename(destination)
    except BaseException:
        shutil.rmtree(temporary)
        raise
    return destination


def train(output, *, resume=False):
    root = Path(output).resolve()
    record = read_json(root / "dpo-config.json")
    with exclusive_run(root):
        try:
            _train(root, record, resume=resume)
        except Exception as error:
            write_json(root / "status.json", {"status": "failed", "stage": "dpo-train", "error": str(error)})
            raise


def _train(root, record, *, resume):
    for key in ("HF_HUB_OFFLINE", "HF_DATASETS_OFFLINE", "TRANSFORMERS_OFFLINE"):
        os.environ[key] = "1"
    cfg = Config(**record["config"])
    if cfg.output != str(root) or read_json(root / "resolved-config.json") != cfg.to_dict():
        raise ValueError("Prepared DPO output/config mismatch")
    source = Path(record["source_run"])
    _, rows, hashes = validate_source(source)
    if hashes != record["source_files"] or sha(root / "preferences.jsonl") != record["preferences_sha256"]:
        raise ValueError("Prepared source data or preferences changed")
    completed = final_checkpoint(root, record)
    if completed is not None:
        if not resume:
            raise ValueError("Final DPO checkpoint already exists; use --resume to reuse it")
        atomic_text(root / "latest-checkpoint.txt", str(completed) + "\n")
        atomic_text(root / "train.complete", "")
        write_json(root / "status.json", {"status": "ready_for_evaluation", "stage": "dpo-train", "updates": cfg.updates})
        return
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
    write_json(root / "train-config.json", cfg.to_dict())
    write_json(root / "trainable-parameters.json", {"count": sum(p.numel() for p in params),
                "names": [name for name, parameter in student.pipe.unet.named_parameters() if parameter.requires_grad]})
    write_json(root / "environment.json", {"python": platform.python_version(), "torch": torch.__version__,
                "cuda": torch.version.cuda, "precision": cfg.precision, "gradient_scaler_initial_scale": 1.0})
    write_json(root / "status.json", {"status": "running", "stage": "dpo-train"})
    # CPU caches contain frozen posterior statistics, not one fixed VAE sample.
    # Each optimizer microbatch samples a fresh posterior and diffusion noise.
    posterior_cache, conditioning_cache = {}, {}

    def frozen_inputs(row):
        index = row["prompt_id"]
        if index not in posterior_cache:
            pixels = torch.cat([image_tensor(image_path(source, name), cfg.student_resolution) for name in row["images"]])
            with torch.no_grad():
                posterior = student.pipe.vae.encode((pixels * 2 - 1).to("cuda")).latent_dist
                mean, std = posterior.mean.cpu(), posterior.std.cpu()
                if not torch.isfinite(mean).all() or not torch.isfinite(std).all():
                    raise FloatingPointError("Non-finite frozen VAE posterior")
                posterior_cache[index] = mean, std
                conditioning_cache[index] = student.conditioning(row["prompt"])[1:].cpu()
        return (*posterior_cache[index], conditioning_cache[index])

    for step in range(cfg.updates):
        started = time.monotonic()
        torch.cuda.reset_peak_memory_stats()

        def backward():
            totals = {key: 0.0 for key in ("loss", "logit", "winner_mse", "loser_mse", "reference_winner_mse", "reference_loser_mse", "implicit_accuracy")}
            ids, sampled_times = [], []
            for _ in range(cfg.accumulation_steps):
                pref = preferences[int(torch.randint(len(preferences), (1,), generator=rng))]
                row = rows[pref["prompt_id"]]
                if row["split"] != "train":
                    raise ValueError("Held-out comparison cannot enter DPO training")
                mean, std, conditioning = frozen_inputs(row)
                posterior_noise = torch.randn(mean.shape, generator=rng)
                latent = (mean + std * posterior_noise) * student.pipe.vae.config.scaling_factor
                order = [pref["winner"], 1 - pref["winner"]]
                latent = latent[order].to("cuda", student.dtype)
                noise, timesteps = paired_noise(latent, rng, scheduler.config.num_train_timesteps)
                noisy = scheduler.add_noise(latent, noise, timesteps)
                current, reference = denoising_errors(student, noisy, timesteps,
                    conditioning.to("cuda").repeat(2, 1, 1), noise, checkpointing=cfg.activation_checkpointing)
                loss, logits = diffusion_dpo_loss(current, reference, record["beta"])
                scaler.scale(loss / cfg.accumulation_steps).backward()
                values = {"loss": loss, "logit": logits.mean(), "winner_mse": current[0, 0], "loser_mse": current[0, 1],
                          "reference_winner_mse": reference[0, 0], "reference_loser_mse": reference[0, 1],
                          "implicit_accuracy": ((logits > 0).float() + 0.5 * (logits == 0).float()).mean()}
                for key, value in values.items():
                    totals[key] += float(value.detach()) / cfg.accumulation_steps
                ids.append(row["prompt_id"])
                sampled_times.append(int(timesteps[0]))
            return {**totals, "prompt_ids": ids, "timesteps": sampled_times}

        def retry(event, result):
            item = {"step": step + 1, **result, **event}
            append(root / "amp-retries.jsonl", item)
            print("AMP_RETRY " + json.dumps(item), flush=True)

        result, grad_norm = scaled_optimizer_update(backward, params, optimizer, scaler, rng, cfg.max_grad_norm, on_retry=retry)
        require_finite_parameters(params)
        torch.cuda.synchronize()
        result = {"step": step + 1, **result, "grad_norm": float(grad_norm), "learning_rate": cfg.learning_rate,
                  "beta": record["beta"], "loss_scale": float(scaler.get_scale()),
                  "step_seconds": time.monotonic() - started, "peak_cuda_gib": torch.cuda.max_memory_allocated() / 2**30}
        append(root / "train.jsonl", result)
        print(json.dumps(result), flush=True)
    _, _, final_hashes = validate_source(source)
    if final_hashes != record["source_files"]:
        raise ValueError("Source inputs changed during training; refusing to save final checkpoint")
    destination = save_final(student, root, record)
    atomic_text(root / "latest-checkpoint.txt", str(destination) + "\n")
    atomic_text(root / "train.complete", "")
    write_json(root / "status.json", {"status": "ready_for_evaluation", "stage": "dpo-train", "updates": cfg.updates})


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    prep = sub.add_parser("prepare", help="CPU: validate source and derive training-only AI preferences; no downloads/copies")
    prep.add_argument("--source", type=Path, required=True)
    prep.add_argument("--output", type=Path, required=True)
    prep.add_argument("--learning-rate", type=float, default=1e-5)
    prep.add_argument("--updates", type=int, default=1000)
    prep.add_argument("--beta", type=float, default=5000.0, help="Official mean-MSE convention; logit uses -0.5*beta")
    prep.add_argument("--accumulation-steps", type=int, default=1)
    prep.add_argument("--tie-tolerance", type=float, default=0.0, help="Exclude training ties within this absolute PickScore margin")
    prep.add_argument("--resume", action="store_true", help="Accept only identical already-prepared settings")
    run = sub.add_parser("train", help="Offline GPU training; final checkpoint only")
    run.add_argument("--output", type=Path, required=True)
    run.add_argument("--resume", action="store_true", help="Reuse final checkpoint or restart interrupted training from base, retaining old logs")
    args = vars(parser.parse_args())
    command = args.pop("command")
    if command == "prepare":
        record = prepare(**args)
        print(json.dumps({"status": "prepared", "eligible_pairs": record["eligible_pairs"], "tied_pairs": record["tied_pairs"]}))
    else:
        train(**args)


if __name__ == "__main__":
    main()
