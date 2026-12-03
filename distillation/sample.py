"""Generate a paired original/adapted image using an exported LoRA checkpoint."""
import argparse
import hashlib
import json
from pathlib import Path

import torch
from peft import set_peft_model_state_dict
from PIL import Image

from .config import Config, write_json
from .models import StudentSampler, require_cuda


@torch.no_grad()
def paired_images(student, prompt, seed):
    """Use exactly the training/evaluation noise, DDIM and float32 VAE path."""
    conditioning = student.conditioning(prompt)
    noise = student.noise(seed)
    with student.original():
        original = student.sample(noise, conditioning)
    return original, student.sample(noise, conditioning)


@torch.no_grad()
def checkpoint_roundtrip(student, checkpoint, noise, conditioning, *, atol=1e-6, rtol=1e-5):
    """Compare current adapter image tensors against its exported/reloaded form.

    Call with the exact adapter from training-state.pt already installed. The
    sampler remains loaded with the exported adapter after this diagnostic.
    Comparing PNGs would hide differences through 8-bit rounding.
    """
    before = student.sample(noise, conditioning)
    student.pipe.unload_lora_weights()
    student.has_adapter = False
    student.load_adapter(checkpoint)
    after = student.sample(noise, conditioning)
    finite = bool(torch.isfinite(before).all() and torch.isfinite(after).all())
    delta = after.double() - before.double()
    result = {
        "status": "within_tolerance" if finite and torch.allclose(before, after, atol=atol, rtol=rtol) else "mismatch",
        "comparison": "training-state adapter versus exported safetensors; identical shared sampler/noise",
        "tensor_shape": list(before.shape), "finite": finite,
        "max_abs": float(delta.abs().max()) if finite else None,
        "relative_l2": float(delta.norm() / before.double().norm().clamp_min(1e-30)) if finite else None,
        "atol": atol, "rtol": rtol,
    }
    return result


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--output", type=Path, default=Path("output/distillation/preview"))
    parser.add_argument("--verify-checkpoint", action="store_true",
                        help="Compare generated tensors from training-state.pt and the exported adapter")
    args = parser.parse_args()
    cfg = Config.load(args.checkpoint / "config.json")
    from .numerics import run_with_numerics
    return run_with_numerics(cfg, 'sampling', _sample, args, cfg, output=args.output)


def _sample(args, cfg):
    require_cuda(cfg)
    student = StudentSampler(cfg, trainable=args.verify_checkpoint)
    args.output.mkdir(parents=True, exist_ok=True)
    metadata = dict(prompt=args.prompt, seed=args.seed, config=cfg.to_dict(),
                    sampler="StudentSampler/DDIM-eta0",
                    initial_noise="CPU float32 normal, then cast to configured precision",
                    vae_precision="float32",
                    checkpoint_sha256=file_sha256(args.checkpoint / "pytorch_lora_weights.safetensors"))
    if args.verify_checkpoint:
        state_path = args.checkpoint / "training-state.pt"
        state = torch.load(state_path, map_location="cpu", weights_only=True)
        if state["config"] != json.loads((args.checkpoint / "config.json").read_text()):
            raise ValueError("Checkpoint config.json differs from training-state.pt")
        set_peft_model_state_dict(student.pipe.unet, state["adapter"], adapter_name="default")
        metadata["training_state_sha256"] = file_sha256(state_path)
        metadata["checkpoint_roundtrip"] = checkpoint_roundtrip(
            student, args.checkpoint, student.noise(args.seed), student.conditioning(args.prompt))
        if metadata["checkpoint_roundtrip"]["status"] != "within_tolerance":
            write_json(args.output / "sampling-report.json", metadata)
            raise RuntimeError("Exported adapter changed generated tensors; see sampling-report.json")
    else:
        student.load_adapter(args.checkpoint)
    original, adapted = paired_images(student, args.prompt, args.seed)
    for name, tensor in (("original", original), ("adapted", adapted)):
        pixels = (tensor[0].clamp(0, 1).permute(1, 2, 0).cpu().numpy() * 255).round().astype("uint8")
        Image.fromarray(pixels).save(args.output / f"{name}.png")
    (args.output / "prompt.txt").write_text(args.prompt + "\n")
    write_json(args.output / "sampling-report.json", metadata)


if __name__ == "__main__":
    main()
