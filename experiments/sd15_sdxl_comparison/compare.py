"""Generate and score paired, unadapted SD1.5/SDXL images at 512px/10 steps.

Run on CUDA: python compare.py --root /path/to/this/directory
All prompts and seeds are selected before generation; no score-based selection.
"""
import argparse
import gc
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import time

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")


def save(path, obj):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def main(root):
    import numpy as np
    import torch
    import torch.nn.functional as F
    from diffusers import DDIMScheduler, StableDiffusionPipeline, StableDiffusionXLPipeline
    from huggingface_hub import HfApi
    from PIL import Image
    from transformers import CLIPModel, CLIPProcessor

    assert torch.cuda.is_available(), "A CUDA GPU is required"
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    root.mkdir(parents=True, exist_ok=True)
    plan = json.loads((root / "protocol.json").read_text())
    protocol_hash = hashlib.sha256((root / "protocol.json").read_bytes()).hexdigest()
    manifest_path = root / "resolved-protocol.json"
    if manifest_path.exists():
        resolved = json.loads(manifest_path.read_text())
        assert resolved["protocol_sha256"] == protocol_hash, "Changed protocol"
    else:
        resolved = {"protocol_sha256": protocol_hash, "protocol": plan, "revisions": {}}
        api = HfApi()
        for name, entry in plan["models"].items():
            resolved["revisions"][name] = api.model_info(
                entry["id"], revision=entry["revision"]
            ).sha
        save(manifest_path, resolved)
    save(root / "environment.json", {
        "gpu": torch.cuda.get_device_name(),
        "cuda": torch.version.cuda,
        "packages": {p: importlib.metadata.version(p) for p in [
            "torch", "diffusers", "transformers", "accelerate", "numpy", "Pillow"
        ]},
    })
    started = time.monotonic()
    pairs = [(p, seed) for p in plan["prompts"] for seed in plan["seeds"]]
    generated_path = root / "generated.json"
    generated = json.loads(generated_path.read_text()) if generated_path.exists() else []
    indexed = {(r["model"], r["prompt_id"], r["seed"]): r for r in generated}
    for name, cls in [("sd15", StableDiffusionPipeline), ("sdxl", StableDiffusionXLPipeline)]:
        missing = [(p, s) for p, s in pairs if (name, p["id"], s) not in indexed]
        if not missing:
            continue
        entry = plan["models"][name]
        print(f"Loading {name}", flush=True)
        pipe = cls.from_pretrained(
            entry["id"], revision=resolved["revisions"][name],
            torch_dtype=torch.float16, variant="fp16", use_safetensors=True,
        ).to("cuda")
        pipe.scheduler = DDIMScheduler.from_config(pipe.scheduler.config)
        pipe.enable_vae_slicing()
        pipe.set_progress_bar_config(disable=True)
        save(root / f"{name}-scheduler.json", dict(pipe.scheduler.config))
        for prompt, seed in missing:
            tick = time.monotonic()
            with torch.inference_mode():
                result = pipe(
                    prompt=prompt["text"], negative_prompt="",
                    height=512, width=512, num_inference_steps=10,
                    guidance_scale=plan["guidance_scale"], eta=0.0,
                    generator=torch.Generator(device="cpu").manual_seed(seed),
                    output_type="pil",
                )
            im = result.images[0]
            assert im.size == (512, 512)
            rel = f"images/{name}/{prompt['id']:04d}-{seed}.png"
            path = root / rel
            path.parent.mkdir(parents=True, exist_ok=True)
            im.save(path)
            flag = getattr(result, "nsfw_content_detected", None)
            record = {
                "model": name, "prompt_id": prompt["id"], "seed": seed,
                "image": rel, "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                "safety_checker_flag": None if flag is None else bool(flag[0]),
                "seconds": time.monotonic() - tick,
            }
            generated.append(record)
            indexed[(name, prompt["id"], seed)] = record
            save(generated_path, generated)
            print(json.dumps({"generated": len(generated), "total": 2 * len(pairs), **record}), flush=True)
        del pipe
        gc.collect()
        torch.cuda.empty_cache()

    assert len(indexed) == 2 * len(pairs)
    print("Scoring all saved PNGs with PickScore in FP32", flush=True)
    reward_entry = plan["models"]["pickscore"]
    processor_entry = plan["models"]["processor"]
    model = CLIPModel.from_pretrained(
        reward_entry["id"], revision=resolved["revisions"]["pickscore"],
        torch_dtype=torch.float32, attn_implementation="eager",
    ).eval().requires_grad_(False).to("cuda")
    processor = CLIPProcessor.from_pretrained(
        processor_entry["id"], revision=resolved["revisions"]["processor"], use_fast=False,
    )
    scores = []
    prompt_by_id = {p["id"]: p["text"] for p in plan["prompts"]}
    with torch.inference_mode():
        for offset in range(0, len(generated), 8):
            batch = generated[offset:offset + 8]
            texts = [prompt_by_id[r["prompt_id"]] for r in batch]
            images = []
            for row in batch:
                path = root / row["image"]
                assert hashlib.sha256(path.read_bytes()).hexdigest() == row["sha256"]
                with Image.open(path) as im:
                    images.append(im.convert("RGB"))
            image_input = processor(images=images, return_tensors="pt").to("cuda")
            text_input = processor(
                text=texts, padding=True, truncation=True, max_length=77, return_tensors="pt"
            ).to("cuda")
            image_features = F.normalize(model.get_image_features(**image_input), dim=-1)
            text_features = F.normalize(model.get_text_features(**text_input), dim=-1)
            values = model.logit_scale.exp() * (image_features * text_features).sum(-1)
            assert torch.isfinite(values).all()
            scores.extend({**r, "pickscore": float(v)} for r, v in zip(batch, values.cpu()))
            save(root / "scores.json", scores)
    score_by_key = {(r["model"], r["prompt_id"], r["seed"]): r["pickscore"] for r in scores}
    matrix = np.array([
        [[score_by_key[(name, p["id"], s)] for name in ["sd15", "sdxl"]]
         for s in plan["seeds"]] for p in plan["prompts"]
    ])
    prompt_means = matrix.mean(axis=1)
    gaps = prompt_means[:, 1] - prompt_means[:, 0]
    rng = np.random.default_rng(329512)
    bootstrap = gaps[rng.integers(0, len(gaps), (10000, len(gaps)))].mean(axis=1)
    summary = {
        "status": "complete", "prompts": len(gaps), "images_per_model": len(pairs),
        "resolution": [512, 512], "steps": 10, "guidance_scale": plan["guidance_scale"],
        "mean_pickscore_sd15": float(prompt_means[:, 0].mean()),
        "mean_pickscore_sdxl": float(prompt_means[:, 1].mean()),
        "sdxl_minus_sd15": float(gaps.mean()),
        "gap_95pct_prompt_bootstrap_interval": np.quantile(bootstrap, [.025, .975]).tolist(),
        "sdxl_higher_score_pair_fraction": float((matrix[:, :, 1] > matrix[:, :, 0]).mean()),
        "sdxl_higher_prompt_mean_fraction": float((gaps > 0).mean()),
        "flagged_images": [r["image"] for r in scores if r["safety_checker_flag"]],
        "prompt_token_lengths": {str(p["id"]): len(processor.tokenizer(p["text"])["input_ids"])
                                 for p in plan["prompts"]},
        "scoring": "Raw PickScore logits, official PIL processor, FP32. No softmax or reward-based image selection.",
        "scope": "Unadapted SD1.5 versus SDXL base 1.0, no refiner. Paired prompts and CPU seeds. Each model retains its pretrained DDIM scheduler configuration.",
        "elapsed_seconds": time.monotonic() - started,
    }
    save(root / "summary.json", summary)
    save(root / "prompt-comparison.json", [
        {"prompt_id": p["id"], "prompt": p["text"], "sd15": float(x[0]),
         "sdxl": float(x[1]), "gap": float(x[1] - x[0])}
        for p, x in zip(plan["prompts"], prompt_means)
    ])
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parent)
    args = parser.parse_args()
    main(args.root)
