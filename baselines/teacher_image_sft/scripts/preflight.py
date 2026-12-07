#!/usr/bin/env python3
"""Check a compute-node environment without fetching model weights."""
import argparse
import hashlib
import importlib.metadata
import json
import platform
import shutil
import sys
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=Path("."))
    parser.add_argument("--cpu-only", action="store_true", help="Only verify source/config syntax and disk; no GPU dependencies.")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    issues = []
    report = {"python": sys.version, "platform": platform.platform()}
    source = json.loads((root / "vendor/diffusers/source.json").read_text())
    for record in source["files"]:
        target = root / "vendor/diffusers" / record["file"]
        if hashlib.sha256(target.read_bytes()).hexdigest() != record["sha256"]:
            issues.append(f"Vendored file changed: {record['file']}")
    report["upstream_commit"] = source["commit"]
    for config_path in sorted((root / "configs").glob("*.json")):
        json.loads(config_path.read_text())
    report["disk_free_gib"] = round(shutil.disk_usage(args.data_root).free / 2**30, 1)
    if not args.cpu_only:
        if sys.version_info[:2] != (3, 11):
            issues.append("Use the Python 3.11 environment created by bootstrap.sh.")
        report["packages"] = {}
        for line in (root / "requirements.txt").read_text().splitlines():
            if "==" not in line or line.startswith("#"):
                continue
            name, expected = line.split("==", 1)
            try:
                actual = importlib.metadata.version(name)
                report["packages"][name] = actual
                if actual.split("+")[0] != expected:
                    issues.append(f"{name}: expected {expected}, found {actual}")
            except importlib.metadata.PackageNotFoundError:
                issues.append(f"Missing package: {name}")
        try:
            import torch
            report["torch_cuda"] = torch.version.cuda
            if not torch.cuda.is_available():
                issues.append("CUDA unavailable. Run this check inside a GPU allocation, not the login node.")
            else:
                props = torch.cuda.get_device_properties(0)
                report["gpu"] = {"name": props.name, "memory_gib": round(props.total_memory / 2**30, 1)}
                # Check actual CUDA execution and FP16 rather than only driver discovery.
                x = torch.ones((16, 16), device="cuda", dtype=torch.float16)
                assert torch.isfinite(x @ x).all()
                torch.cuda.synchronize()
                # Nominal 24 GB cards can expose about 22.5 GiB to CUDA.
                if props.total_memory < 22 * 2**30:
                    issues.append("This initial configuration targets a GPU with at least 24 GB VRAM.")
            import diffusers, transformers, peft, datasets, torchvision  # noqa: F401
            from diffusers import StableDiffusionPipeline, StableDiffusionXLPipeline  # noqa: F401
        except Exception as error:
            issues.append(f"GPU/library check failed: {type(error).__name__}: {error}")
    report["issues"] = issues
    report["ok"] = not issues
    print(json.dumps(report, indent=2))
    return 1 if issues else 0


if __name__ == "__main__":
    raise SystemExit(main())
