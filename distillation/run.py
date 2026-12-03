"""Run from the repository root: python -m distillation.run all --config ..."""
import argparse
import subprocess
import sys

from .config import Config, read_prompts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["all", "cache-teacher", "cache-original", "geometry", "train"])
    parser.add_argument("--config", required=True)
    parser.add_argument("--resume", help="Checkpoint directory; train stage only")
    args = parser.parse_args()
    cfg = Config.load(args.config)
    prompts = read_prompts(cfg.prompts)
    if args.resume and args.stage != "train":
        parser.error("--resume is only supported for the train stage")
    if args.stage == "all":
        # Separate processes release CUDA contexts/models between stages.
        for stage in ("cache-teacher", "cache-original", "geometry", "train"):
            subprocess.run([sys.executable, "-m", "distillation.run", stage,
                            "--config", args.config], check=True)
        return
    from .numerics import strict_numerics
    with strict_numerics(enabled=cfg.strict_numerics):
        from .models import require_cuda
        require_cuda(cfg)
        if args.stage == "train":
            from .train import train
            train(cfg, prompts, resume=args.resume)
        else:
            from .prepare import cache_teacher, cache_original, estimate_geometry
            {"cache-teacher": cache_teacher, "cache-original": cache_original,
             "geometry": estimate_geometry}[args.stage](cfg, prompts)


if __name__ == "__main__":
    main()
