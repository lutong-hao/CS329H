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
from .public_banks import atomic_json
from .prepare import atomic_save, initialize_output, load, sample_seed
from .precision import scaled_optimizer_update
from .prompt_sampling import PromptSampler
from .diagnostic_metrics import diversity
from .integrity import digest as file_digest, verify_geometry_receipt, verify_receipt
from .teacher_bank import counts as teacher_counts, training_samples


def save_checkpoint(student, optimizer, scaler, rng, cfg, geometry_hash, step, root, prompt_sampler):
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
        "prompt_sampling_state": prompt_sampler.checkpoint_metadata(step, cfg.accumulation_steps),
    }, destination / "training-state.pt")
    write_json(destination / "config.json", cfg.to_dict())
    write_json(destination / 'checkpoint-integrity.json', {
        'step': step,
        'geometry_sha256': geometry_hash,
        'sha256': {name: file_digest(destination / name) for name in (
            'pytorch_lora_weights.safetensors', 'training-state.pt', 'config.json')},
    })
    (root / "latest-checkpoint.txt").write_text(str(destination.resolve()) + "\n")
    print(f"Saved {destination}", flush=True)


def training_stop_step(cfg, stop_after_updates=None):
    """Absolute execution boundary; never changes the saved training config."""
    if stop_after_updates is None:
        return cfg.updates
    if type(stop_after_updates) is not int or not 1 <= stop_after_updates <= cfg.updates:
        raise ValueError('stop_after_updates must be a positive integer <= configured updates')
    return stop_after_updates


def train(cfg, prompts, resume=None, *, stop_after_updates=None):
    from .numerics import run_with_numerics
    training_stop_step(cfg, stop_after_updates)
    return run_with_numerics(cfg, 'train', _train, cfg, prompts, resume=resume,
                             stop_after_updates=stop_after_updates)


def _train(cfg, prompts, resume=None, *, stop_after_updates=None):
    stop_step = training_stop_step(cfg, stop_after_updates)
    root = initialize_output(cfg, prompts)
    verify_geometry_receipt(root, cfg)
    bank = load(root / "geometry.pt")
    target_counts = teacher_counts(bank, feature_key='teacher_features',
                                  required=getattr(cfg, 'variable_teacher_samples', False))
    if len(target_counts) != len(prompts):
        raise ValueError('Teacher bank length does not match training prompts')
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
    prompt_sampler = PromptSampler(len(prompts), cfg.seed, cfg.prompt_sampling)
    student = StudentSampler(cfg, trainable=True)
    features = PickScoreFeatures(cfg)
    params = student.parameters()
    optimizer = torch.optim.AdamW(params, lr=cfg.learning_rate, weight_decay=0.0)
    scaler = torch.amp.GradScaler("cuda", enabled=cfg.precision == "fp16", init_scale=1024.0)
    geometry = {k: bank[k].to("cuda") for k in ("U", "root")}
    transport = Transport(cfg.epsilon)
    start = 0
    if resume:
        verify_receipt(resume, 'checkpoint-integrity.json', required=('pytorch_lora_weights.safetensors', 'training-state.pt', 'config.json'))
        state = load(Path(resume) / "training-state.pt")
        if state["geometry_hash"] != geometry_hash:
            raise ValueError("Resume checkpoint was trained with a different geometry file")
        ignored = {"updates", "checkpoint_every"}
        saved_config = Config(**state["config"]).to_dict()
        current_config = cfg.to_dict()
        if any(saved_config.get(k) != current_config.get(k)
               for k in (saved_config.keys() | current_config.keys()) - ignored):
            raise ValueError("Resume may change only updates and checkpoint_every")
        prompt_sampler.validate_checkpoint(state.get("prompt_sampling_state"), state["step"], cfg.accumulation_steps)
        set_peft_model_state_dict(student.pipe.unet, state["adapter"], adapter_name="default")
        optimizer.load_state_dict(state["optimizer"])
        scaler.load_state_dict(state["scaler"])
        rng.set_state(state["rng"])
        torch.set_rng_state(state["torch_rng"])
        torch.cuda.set_rng_state_all(state["cuda_rng"])
        start = state["step"]
    elif (root / "train.jsonl").exists():
        raise ValueError("Training log already exists; use --resume or a fresh output directory")
    else:
        atomic_save({'adapter': {k: v.detach().cpu().clone() for k, v in get_peft_model_state_dict(student.pipe.unet).items()},
                     'optimizer': optimizer.state_dict(), 'scaler': scaler.state_dict(),
                     'rng': rng.get_state(), 'torch_rng': torch.get_rng_state(),
                     'cuda_rng': torch.cuda.get_rng_state_all(), 'config': cfg.to_dict(),
                     'geometry_hash': geometry_hash, 'step': 0,
                     'prompt_sampling_state': prompt_sampler.checkpoint_metadata(0, cfg.accumulation_steps)},
                    root / 'initial-training-state.pt')
    atomic_json(root / "train-config.json", cfg.to_dict())
    write_json(root / "trainable-parameters.json", {
        "count": sum(p.numel() for p in params),
        "names": [n for n, p in student.pipe.unet.named_parameters() if p.requires_grad],
        "gradient_steps": cfg.gradient_steps, "student_steps": cfg.student_steps,
    })
    execution = dict(configured_updates=cfg.updates, start_step=start,
                     stop_after_updates=stop_after_updates, execution_stop_step=stop_step)
    write_json(root / 'train-execution.json', dict(execution, status='running'))
    if start >= stop_step:
        write_json(root / 'train-execution.json', dict(execution, status='already_at_execution_limit',
                   completed_updates=start))
        return
    # Small frozen text-conditioning cache; detach and keep it on CPU.
    conditioning_bank = [student.conditioning(p).cpu() for p in prompts]
    with torch.no_grad():
        text_bank = [features.encode_text([p]).cpu() for p in prompts]

    for step in range(start, stop_step):
        started = time.monotonic()
        torch.cuda.reset_peak_memory_stats()

        def backward():
            totals = {"loss": 0.0, "transport": 0.0, "preservation": 0.0}
            diagnostics = {k: 0.0 for k in ("student_pickscore", "original_pickscore", "teacher_pickscore", "pickscore_gain", "projected_drift_squared",
                                             "student_diversity_squared", "original_diversity_squared", "teacher_diversity_squared")}
            prompt_ids = []
            sample_counts = []
            for micro in range(cfg.accumulation_steps):
                prompt_id = prompt_sampler.draw(step * cfg.accumulation_steps + micro, rng)
                prompt_ids.append(prompt_id)
                conditioning = conditioning_bank[prompt_id].to("cuda")
                # Select before constructing seeds so each ragged OT problem
                # uses its actual target count, with equal weight per prompt.
                student_count, selection = training_samples(cfg, int(target_counts[prompt_id]), rng)
                sample_counts.append(dict(student=student_count, teacher=len(selection)))
                seeds = [sample_seed(cfg.seed, f"training-{step}-{micro}", prompt_id, j)
                         for j in range(student_count)]
                current, reference, prefixes = [], [], []
                # First pass: sample the entire empirical distribution without a graph.
                # Both original and adapted student use identical noise/CFG/scheduler.
                with torch.no_grad():
                    for seed in seeds:
                        noise = student.noise(seed)
                        with student.original():
                            prefix = (student.freeze_prefix(noise, conditioning, cfg.lora_active_steps)
                                      if cfg.lora_active_steps is not None else None)
                            image = student.sample(noise, conditioning, prefix=prefix)
                            reference.append(features.encode_images(image))
                        # The base prefix is identical for the reference, adapter and gradient replay.
                        prefixes.append(prefix)
                        image = student.sample(noise, conditioning, prefix=prefix)
                        current.append(features.encode_images(image))
                x = torch.cat(current).detach().requires_grad_(True)
                x0 = torch.cat(reference).detach()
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
                              'student_diversity_squared': diversity(x)['feature_pairwise_squared_l2'],
                              'original_diversity_squared': diversity(x0)['feature_pairwise_squared_l2'],
                              'teacher_diversity_squared': diversity(target)['feature_pairwise_squared_l2']}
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
                del current, reference, x, x0, loss, alignment, reg, image

                # Replay one image at a time; weights stay fixed until ALL VJPs are
                # accumulated. Each graph covers only the final gradient_steps.
                for j, seed in enumerate(seeds):
                    image = student.sample(student.noise(seed), conditioning, cfg.gradient_steps,
                                           prefix=prefixes[j])
                    f = features.encode_images(image)
                    vjp = (f * feature_grad[j:j + 1]).sum() / cfg.accumulation_steps
                    if not torch.isfinite(vjp):
                        raise FloatingPointError("Non-finite unscaled replay VJP")
                    scaler.scale(vjp).backward()
                    del image, f, vjp

            return dict(totals=totals, diagnostics=diagnostics, prompt_ids=prompt_ids,
                        ot_sample_counts=sample_counts)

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
               "ot_sample_counts": result['ot_sample_counts'],
               "learning_rate": optimizer.param_groups[0]['lr'],
               "step_seconds": time.monotonic() - started, "grad_norm": float(grad_norm),
               "peak_cuda_gib": torch.cuda.max_memory_allocated() / 2**30}
        if cfg.prompt_sampling == "shuffled_epochs":
            row["prompt_sampling"] = prompt_sampler.update_metadata(step, cfg.accumulation_steps)
        with (root / "train.jsonl").open("a") as stream:
            stream.write(json.dumps(row) + "\n")
        print(json.dumps(row), flush=True)
        if (step + 1) % cfg.checkpoint_every == 0 or step + 1 == stop_step:
            save_checkpoint(student, optimizer, scaler, rng, cfg, geometry_hash, step + 1, root, prompt_sampler)
    write_json(root / 'train-execution.json', dict(execution, completed_updates=stop_step,
               status='execution_limit_reached' if stop_step < cfg.updates else 'complete'))
