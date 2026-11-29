"""Generate a paired original/adapted image using an exported LoRA checkpoint."""
import argparse
from pathlib import Path

import torch
from diffusers import DDIMScheduler, StableDiffusionPipeline

from .config import Config
from .models import dtype_for, require_cuda


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--output", type=Path, default=Path("output/distillation/preview"))
    args = parser.parse_args()
    cfg = Config.load(args.checkpoint / "config.json")
    require_cuda(cfg)
    pipe = StableDiffusionPipeline.from_pretrained(
        cfg.student_model, revision=cfg.student_revision, torch_dtype=dtype_for(cfg),
        variant=cfg.student_variant, use_safetensors=True,
    ).to("cuda")
    pipe.scheduler = DDIMScheduler.from_config(pipe.scheduler.config)
    args.output.mkdir(parents=True, exist_ok=True)
    for name in ("original", "adapted"):
        if name == "adapted":
            pipe.load_lora_weights(
                str(args.checkpoint), weight_name="pytorch_lora_weights.safetensors",
                local_files_only=True, use_safetensors=True,
            )
        image = pipe(
            args.prompt, negative_prompt="", num_inference_steps=cfg.student_steps,
            height=cfg.student_resolution, width=cfg.student_resolution,
            guidance_scale=cfg.student_guidance, eta=0.0,
            generator=torch.Generator(device="cpu").manual_seed(args.seed),
        ).images[0]
        image.save(args.output / f"{name}.png")
    (args.output / "prompt.txt").write_text(args.prompt + "\n")


if __name__ == "__main__":
    main()
