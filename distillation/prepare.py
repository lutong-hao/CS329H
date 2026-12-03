"""Cache normal generations, then freeze a balanced anchor geometry."""
import hashlib
from pathlib import Path

import torch
from diffusers import DDIMScheduler, StableDiffusionXLPipeline

from .config import fingerprint, protocol, write_json
from .models import PickScoreFeatures, StudentSampler, dtype_for


def sample_seed(base, source, prompt_index, sample_index):
    key = f"{base}:{source}:{prompt_index}:{sample_index}".encode()
    return int.from_bytes(hashlib.sha256(key).digest()[:8], "little") % (2**63 - 1)


def atomic_save(value, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(value, temporary)
    temporary.replace(path)


def load(path):
    return torch.load(path, map_location="cpu", weights_only=True)


def cache_path(root, source, prompt_index, sample_index):
    return Path(root) / "images" / source / f"{prompt_index:06d}" / f"{sample_index:04d}.pt"


def initialize_output(cfg, prompts):
    import json
    root = Path(cfg.output)
    root.mkdir(parents=True, exist_ok=True)
    expected = protocol(cfg, prompts)
    path = root / "protocol.json"
    if path.exists():
        if json.loads(path.read_text()) != expected:
            raise ValueError(f"Cache protocol changed. Choose a fresh output directory: {root}")
    else:
        write_json(path, expected)
    return root


def cache_teacher(cfg, prompts):
    from .numerics import run_with_numerics
    return run_with_numerics(cfg, 'cache-teacher', _cache_teacher, cfg, prompts)


def _cache_teacher(cfg, prompts):
    root = initialize_output(cfg, prompts)
    missing = [(i, j) for i in range(len(prompts)) for j in range(cfg.teacher_samples)
               if not cache_path(root, "teacher", i, j).exists()]
    if not missing:
        print("Teacher cache already complete", flush=True)
        return
    pipe = StableDiffusionXLPipeline.from_pretrained(
        cfg.teacher_model, revision=cfg.teacher_revision, torch_dtype=dtype_for(cfg),
        variant=cfg.teacher_variant, use_safetensors=True,
    )
    pipe.scheduler = DDIMScheduler.from_config(pipe.scheduler.config)
    # Inference-only offload keeps SDXL practical on GPUs with limited memory.
    pipe.enable_model_cpu_offload()
    pipe.enable_vae_slicing()
    pipe.set_progress_bar_config(disable=True)
    for i, j in missing:
        seed = sample_seed(cfg.seed, "teacher", i, j)
        with torch.no_grad():
            image = pipe(
                prompt=prompts[i], negative_prompt="", height=cfg.teacher_resolution,
                width=cfg.teacher_resolution, num_inference_steps=cfg.teacher_steps,
                guidance_scale=cfg.teacher_guidance, eta=0.0,
                generator=torch.Generator(device="cpu").manual_seed(seed), output_type="pt",
            ).images
        atomic_save({"image": image.cpu().float(), "seed": seed}, cache_path(root, "teacher", i, j))
        print(f"teacher prompt={i + 1}/{len(prompts)} sample={j + 1}/{cfg.teacher_samples}", flush=True)


def cache_original(cfg, prompts):
    from .numerics import run_with_numerics
    return run_with_numerics(cfg, 'cache-original', _cache_original, cfg, prompts)


def _cache_original(cfg, prompts):
    root = initialize_output(cfg, prompts)
    missing = [(i, j) for i in range(len(prompts)) for j in range(cfg.anchors_per_source)
               if not cache_path(root, "original", i, j).exists()]
    if not missing:
        print("Original-student anchor cache already complete", flush=True)
        return
    student = StudentSampler(cfg)
    last_prompt, conditioning = None, None
    for i, j in missing:
        if last_prompt != i:
            conditioning = student.conditioning(prompts[i])
            last_prompt = i
        seed = sample_seed(cfg.seed, "original-anchor", i, j)
        image = student.sample(student.noise(seed), conditioning)
        atomic_save({"image": image.cpu().float(), "seed": seed}, cache_path(root, "original", i, j))
        print(f"original prompt={i + 1}/{len(prompts)} sample={j + 1}/{cfg.anchors_per_source}", flush=True)


def estimate_geometry(cfg, prompts):
    from .numerics import run_with_numerics
    return run_with_numerics(cfg, 'generated-geometry', _estimate_geometry, cfg, prompts)


def _estimate_geometry(cfg, prompts):
    root = initialize_output(cfg, prompts)
    feature_model = PickScoreFeatures(cfg)
    teacher_features, original_features, gradients = [], [], []
    teacher_scores, original_scores = [], []
    for i, prompt in enumerate(prompts):
        text = feature_model.encode_text([prompt])
        banks = {}
        for source, count in (("teacher", cfg.teacher_samples), ("original", cfg.anchors_per_source)):
            features = []
            for j in range(count):
                path = cache_path(root, source, i, j)
                if not path.exists():
                    raise FileNotFoundError(f"Run both cache stages first; missing {path}")
                with torch.no_grad():
                    feature = feature_model.encode_images(load(path)["image"].to("cuda"))
                features.append(feature.cpu())
            banks[source] = torch.cat(features)
        teacher_features.append(banks["teacher"])
        original_features.append(banks["original"])
        # EXACTLY half teacher and half ORIGINAL student for every prompt.
        anchor = torch.cat([banks["teacher"][:cfg.anchors_per_source], banks["original"]]).to("cuda")
        g = feature_model.gradients(anchor, text.expand(len(anchor), -1)).cpu()
        if not torch.isfinite(g).all():
            raise FloatingPointError("Non-finite PickScore gradient")
        gradients.append(g)
        with torch.no_grad():
            teacher_scores.append(feature_model.score(banks["teacher"].to("cuda"), text).cpu())
            original_scores.append(feature_model.score(banks["original"].to("cuda"), text).cpu())
        print(f"geometry features/gradients prompt={i + 1}/{len(prompts)}", flush=True)

    g = torch.stack(gradients).double()  # [prompts, 2 * anchors_per_source, d]
    flat = g.flatten(0, 1)
    # Uncentered second moment: no gradient normalization, whitening, or ridge.
    h = flat.T @ flat / len(flat)
    eigenvalues, eigenvectors = torch.linalg.eigh((h + h.T) / 2)
    eigenvalues = eigenvalues.flip(0).clamp_min(0)
    available = int((eigenvalues > eigenvalues[0] * 1e-10).sum())
    if cfg.rank > available:
        raise ValueError(f"Requested rank {cfg.rank}, numerical rank is {available}; lower rank or add anchors/prompts")
    u = eigenvectors.flip(1)[:, :cfg.rank]
    projected = g @ u
    hc = torch.einsum("nlk,nlj->nkj", projected, projected) / g.shape[1]
    ev, evec = torch.linalg.eigh((hc + hc.transpose(-1, -2)) / 2)
    roots = (evec * ev.clamp_min(0).sqrt().unsqueeze(-2)) @ evec.transpose(-1, -2)
    saved_protocol = protocol(cfg, prompts)
    result = {
        "protocol": saved_protocol, "protocol_hash": fingerprint(saved_protocol),
        "H": h, "U": u.float(), "Hc": hc.float(), "root": roots.float(),
        "eigenvalues": eigenvalues, "gradients": g.float(),
        "teacher_features": torch.stack(teacher_features),
        "original_anchor_features": torch.stack(original_features),
        "teacher_scores": torch.stack(teacher_scores),
        "original_scores": torch.stack(original_scores),
    }
    atomic_save(result, root / "geometry.pt")
    report = {
        "coordinates": saved_protocol["features"], "feature_dimension": h.shape[0],
        "prompts": len(prompts), "anchors_per_prompt": g.shape[1], "rank": cfg.rank,
        "numerical_rank": available, "trace_H": float(h.trace()),
        "retained_energy": float(eigenvalues[:cfg.rank].sum() / eigenvalues.sum()),
        "eigenvalues": eigenvalues.tolist(),
        "teacher_mean_pickscore": float(result["teacher_scores"].mean()),
        "original_mean_pickscore": float(result["original_scores"].mean()),
        "note": "Training-anchor diagnostics only; not held-out evaluation or proof of teacher superiority.",
    }
    write_json(root / "geometry-report.json", report)
    print(f"Saved H={tuple(h.shape)}, U={tuple(u.shape)}, Hc={tuple(hc.shape)}; retained energy={report['retained_energy']:.4f}", flush=True)
