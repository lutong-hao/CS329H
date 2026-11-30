"""Generate a paired original/adapted image using an exported LoRA checkpoint."""
import argparse
from pathlib import Path

import torch
from diffusers import DDIMScheduler, StableDiffusionPipeline

from .config import Config
from .models import StudentSampler, require_cuda, load_adapter


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--output", type=Path, default=Path("output/distillation/preview"))
    args = parser.parse_args()
    cfg = Config.load(args.checkpoint / "config.json")
    require_cuda(cfg)
    student = StudentSampler(cfg)
    pipe = student.pipe
    conditioning = student.conditioning(args.prompt)
    noise = student.noise(args.seed)
    args.output.mkdir(parents=True, exist_ok=True)
    for name in ("original", "adapted"):
        if name == "adapted":
            load_adapter(student, args.checkpoint)
        from PIL import Image
        with torch.no_grad():
            image = student.sample(noise, conditioning)
        array = (image[0].permute(1, 2, 0).cpu().clamp(0, 1).numpy() * 255).round().astype("uint8")
        Image.fromarray(array).save(args.output / f"{name}.png")
    (args.output / "prompt.txt").write_text(args.prompt + "\n")


if __name__ == "__main__":
    main()
