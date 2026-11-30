"""Selective OT distillation with memory-bounded feature-gradient replay."""
import hashlib
import json
import time
from pathlib import Path

import torch
from diffusers import StableDiffusionPipeline
from diffusers.utils import convert_state_dict_to_diffusers
from peft import get_peft_model_state_dict, set_peft_model_state_dict

from .transport import Transport, preservation
from .config import Config, fingerprint, protocol, write_json
from .models import PickScoreFeatures, StudentSampler
from .prepare import atomic_save, initialize_output, load, sample_seed
from .precision import scaled_optimizer_update


def save_checkpoint(student, optimizer, scaler, rng, cfg, geometry_hash, step, root):
    from .probe import file_hash
    destination = root / f"checkpoint-{step:06d}"
    destination.mkdir(parents=True, exist_ok=True)
    state = {k: v.detach().cpu().clone() for k, v in get_peft_model_state_dict(student.pipe.unet).items()}
    StableDiffusionPipeline.save_lora_weights(
        save_directory=str(destination), unet_lora_layers=convert_state_dict_to_diffusers(state),
        safe_serialization=True,
    )
    atomic_save({
        "adapter": state, "optimizer": optimizer.state_dict(), "scaler": scaler.state_dict(),
        "rng": rng.get_state(), "torch_rng": torch.get_rng_state(),
        "cuda_rng": torch.cuda.get_rng_state_all(), "step": step,
        "config": cfg.to_dict(), "geometry_hash": geometry_hash,
        "adapter_sha256": file_hash(destination / "pytorch_lora_weights.safetensors"),
        "artifact_hashes": {name: file_hash(root / name) for name in
            ("geometry.pt", "comparison-features.pt", "data/comparisons.jsonl", "protocol.json") if (root / name).is_file()},
    }, destination / "training-state.pt")
    write_json(destination / "config.json", cfg.to_dict())
    (root / "latest-checkpoint.txt").write_text(str(destination.resolve()) + "\n")
    print(f"Saved {destination}", flush=True)


def train(cfg, prompts, resume=None):
    root = initialize_output(cfg, prompts)
    bank = load(root / "geometry.pt")
    if bank["protocol_hash"] != fingerprint(protocol(cfg, prompts)):
        raise ValueError("Geometry protocol does not match this run")
    # Bind resumes to actual matrices/bank, not just generation settings.
    with (root / "geometry.pt").open("rb") as stream:
        digest = hashlib.sha256()
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
        geometry_hash = digest.hexdigest()
    torch.manual_seed(cfg.seed)
    torch.cuda.manual_seed_all(cfg.seed)
    rng = torch.Generator(device="cpu").manual_seed(cfg.seed)
    student = StudentSampler(cfg, trainable=True)
    features = PickScoreFeatures(cfg)
    params = student.parameters()
    optimizer = torch.optim.AdamW(params, lr=cfg.learning_rate, weight_decay=0.0)
    scaler = torch.amp.GradScaler("cuda", enabled=cfg.precision == "fp16", init_scale=1024.0)
    geometry = {k: bank[k].to("cuda") for k in ("U", "root")}
    geometry["global_Hc"] = (bank["U"].double().T @ bank["H"].double() @ bank["U"].double()).float().to("cuda")
    transport = Transport(cfg.epsilon, cfg.metric, cfg.local_metric_weight)
    from .diagnostics import diversity
    from .probe import compare_features
    start = 0
    if resume:
        state = load(Path(resume) / "training-state.pt")
        if state["geometry_hash"] != geometry_hash:
            raise ValueError("Resume checkpoint was trained with a different geometry file")
        state["config"] = Config(**state["config"]).to_dict()
        ignored = {"updates", "checkpoint_every"}
        if any(state["config"].get(k) != v for k, v in cfg.to_dict().items() if k not in ignored):
            raise ValueError("Resume may change only updates and checkpoint_every")
        set_peft_model_state_dict(student.pipe.unet, state["adapter"], adapter_name="default")
        optimizer.load_state_dict(state["optimizer"])
        scaler.load_state_dict(state["scaler"])
        rng.set_state(state["rng"])
        torch.set_rng_state(state["torch_rng"])
        torch.cuda.set_rng_state_all(state["cuda_rng"])
        start = state["step"]
    elif (root / "train.jsonl").exists():
        raise ValueError("Training log already exists; use --resume or a fresh output directory")
    if not resume:
        save_checkpoint(student, optimizer, scaler, rng, cfg, geometry_hash, 0, root)
    write_json(root / "train-config.json", cfg.to_dict())
    write_json(root / "trainable-parameters.json", {
        "count": sum(p.numel() for p in params),
        "names": [n for n, p in student.pipe.unet.named_parameters() if p.requires_grad],
        "gradient_steps": cfg.gradient_steps, "student_steps": cfg.student_steps,
    })
    # Small frozen text-conditioning cache; detach and keep it on CPU.
    conditioning_bank = [student.conditioning(p).cpu() for p in prompts]
    with torch.no_grad():
        text_bank = [features.encode_text([p]).cpu() for p in prompts]

    for step in range(start, cfg.updates):
        started = time.monotonic()
        torch.cuda.reset_peak_memory_stats()

        before_parameters = [p.detach().clone() for p in params]

        def backward():
            totals = {"loss": 0.0, "transport": 0.0, "preservation": 0.0}
            diagnostics = {k: 0.0 for k in ("student_pickscore", "original_pickscore", "teacher_pickscore", "pickscore_gain", "projected_drift_squared", "student_diversity", "original_diversity", "teacher_diversity")}
            prompt_ids = []
            for micro in range(cfg.accumulation_steps):
                if cfg.accumulation_steps == 1:
                    prompt_id = int(torch.randint(len(prompts), (1,), generator=rng))
                else:
                    if micro % len(prompts) == 0:
                        prompt_order = torch.randperm(len(prompts), generator=rng)
                    prompt_id = int(prompt_order[micro % len(prompts)])
                prompt_ids.append(prompt_id)
                conditioning = conditioning_bank[prompt_id].to("cuda")
                seeds = [sample_seed(cfg.seed, f"training-{step}-{micro}", prompt_id, j)
                         for j in range(cfg.student_batch)]
                current, reference = [], []
                # First pass: sample the entire empirical distribution without a graph.
                # Both original and adapted student use identical noise/CFG/scheduler.
                with torch.no_grad():
                    for seed in seeds:
                        noise = student.noise(seed)
                        with student.original():
                            image = student.sample(noise, conditioning)
                            reference.append(features.encode_images(image))
                        image = student.sample(noise, conditioning)
                        current.append(features.encode_images(image))
                x = torch.cat(current).detach().requires_grad_(True)
                x0 = torch.cat(reference).detach()
                selection = torch.randperm(cfg.teacher_samples, generator=rng)[:cfg.teacher_batch]
                target = bank["teacher_features"][prompt_id, selection].to("cuda")
                alignment = transport(x[None], target[None], geometry,
                                      torch.tensor([prompt_id], device="cuda"))
                reg = preservation(x, x0, geometry["U"])
                loss = alignment + cfg.preservation_weight * reg
                with torch.no_grad():
                    text = text_bank[prompt_id].to('cuda')
                    score = features.score(x, text).mean()
                    original_score = features.score(x0, text).mean()
                    values = {'student_pickscore': score, 'original_pickscore': original_score,
                              'teacher_pickscore': features.score(target, text).mean(),
                              'pickscore_gain': score - original_score,
                              'projected_drift_squared': ((x - x0) @ geometry['U']).square().sum(-1).mean(),
                              'student_diversity': diversity(x), 'original_diversity': diversity(x0), 'teacher_diversity': diversity(target)}
                    for key, value in values.items():
                        diagnostics[key] += float(value) / cfg.accumulation_steps
                if not torch.isfinite(loss):
                    raise FloatingPointError("Non-finite loss; inspect geometry scale and precision")
                # Differentiate the full multi-image OT objective BEFORE replaying
                # images individually. This is not per-image OT or detached training.
                feature_grad = torch.autograd.grad(loss, x)[0].detach()
                if not torch.isfinite(feature_grad).all():
                    raise FloatingPointError("Non-finite feature gradient")
                for name, value in (("loss", loss), ("transport", alignment), ("preservation", reg)):
                    totals[name] += float(value.detach()) / cfg.accumulation_steps
                first_pass = x.detach()
                del current, reference, x, x0, loss, alignment, reg, image

                # Replay one image at a time; weights stay fixed until ALL VJPs are
                # accumulated. Each graph covers only the final gradient_steps.
                for j, seed in enumerate(seeds):
                    image = student.sample(student.noise(seed), conditioning, cfg.gradient_steps)
                    f = features.encode_images(image)
                    check = compare_features(first_pass[j:j + 1], f)
                    if check["status"] == "severe":
                        raise FloatingPointError(f"Training replay mismatch: {check}")
                    vjp = (f * feature_grad[j:j + 1]).sum() / cfg.accumulation_steps
                    if not torch.isfinite(vjp):
                        raise FloatingPointError("Non-finite unscaled replay VJP")
                    scaler.scale(vjp).backward()
                    del image, f, vjp

            return dict(totals=totals, diagnostics=diagnostics, prompt_ids=prompt_ids)

        def record_amp_retry(event, result):
            retry = {"step": step + 1, "prompt_ids": result["prompt_ids"],
                     **result["totals"], **event}
            with (root / "amp-retries.jsonl").open("a") as stream:
                stream.write(json.dumps(retry) + "\n")
            print("AMP_RETRY " + json.dumps(retry), flush=True)

        result, grad_norm = scaled_optimizer_update(
            backward, params, optimizer, scaler, rng, cfg.max_grad_norm,
            on_retry=record_amp_retry,
        )
        torch.cuda.synchronize()
        row = {"step": step + 1, **result["totals"], **result["diagnostics"],
               "prompt_ids": result["prompt_ids"],
               "parameter_delta_l2": sum(float((p.detach().double() - old.double()).square().sum()) for p, old in zip(params, before_parameters)) ** .5,
               "clipping_factor": min(1.0, cfg.max_grad_norm / (float(grad_norm) + 1e-6)),
               "learning_rate": optimizer.param_groups[0]['lr'],
               "step_seconds": time.monotonic() - started, "grad_norm": float(grad_norm),
               "peak_cuda_gib": torch.cuda.max_memory_allocated() / 2**30}
        with (root / "train.jsonl").open("a") as stream:
            stream.write(json.dumps(row) + "\n")
        print(json.dumps(row), flush=True)
        if (step + 1) % cfg.checkpoint_every == 0 or step + 1 == cfg.updates:
            save_checkpoint(student, optimizer, scaler, rng, cfg, geometry_hash, step + 1, root)
