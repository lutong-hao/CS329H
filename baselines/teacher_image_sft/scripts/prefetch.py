#!/usr/bin/env python3
"""Download pinned inference/training model files on an internet-enabled node."""
import argparse
import json
import re
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/pilot.json"))
    parser.add_argument("--model", choices=("teacher", "student", "both"), default="both")
    args = parser.parse_args()
    from huggingface_hub import snapshot_download
    config = json.loads(args.config.read_text())
    for role in ("teacher", "student") if args.model == "both" else (args.model,):
        model = config["models"][role]
        if not re.fullmatch(r"[a-f0-9]{40}", model["revision"]):
            parser.error("Pin model revisions to immutable commit hashes before prefetch")
        # Only Diffusers component configs/tokenizers and default safetensors.
        # Excludes alternative formats, original monolithic checkpoints and fp16 duplicates.
        destination = snapshot_download(
            repo_id=model["id"], revision=model["revision"],
            max_workers=1,
            allow_patterns=["model_index.json", "scheduler/*", "tokenizer/*", "tokenizer_2/*",
                            "feature_extractor/*", "text_encoder/config.json", "text_encoder/model.safetensors",
                            "text_encoder_2/config.json", "text_encoder_2/model.safetensors",
                            "unet/config.json", "unet/diffusion_pytorch_model.safetensors",
                            "vae/config.json", "vae/diffusion_pytorch_model.safetensors",
                            "safety_checker/config.json", "safety_checker/model.safetensors"],
        )
        print(f"{role}: {destination}", flush=True)


if __name__ == "__main__":
    main()
