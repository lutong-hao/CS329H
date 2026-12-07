"""Environment check for SPOT-Diffusion (TODO 0.1).

Run it on every machine you use (laptop and GPU cluster):

    uv run python scripts/check_env.py           # quick checks
    uv run python scripts/check_env.py --clip    # also download and test CLIP (~900 MB)

Each check prints PASS / WARN / FAIL. Only FAIL makes the script exit non-zero.
"""

from __future__ import annotations

import argparse
import importlib
import importlib.metadata as md
import os
import platform
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

RESULTS: list[str] = []


def report(status: str, name: str, detail: str = "") -> None:
    """Record a PASS/WARN/FAIL status in RESULTS and print one aligned result line."""
    RESULTS.append(status)
    print(f"[{status:4}] {name}" + (f": {detail}" if detail else ""))


def check_python() -> None:
    """Fail unless the interpreter is Python 3.10-3.12."""
    v = sys.version_info
    ok = (3, 10) <= (v.major, v.minor) < (3, 13)
    report("PASS" if ok else "FAIL", "python", f"{platform.python_version()} ({sys.executable})")


def check_packages() -> None:
    """Import each required package and report its installed version (keys are module names, values dist names)."""
    pkgs = {
        "torch": "torch", "torchvision": "torchvision", "diffusers": "diffusers",
        "transformers": "transformers", "accelerate": "accelerate", "peft": "peft",
        "open_clip": "open_clip_torch", "datasets": "datasets", "geomloss": "geomloss",
        "sklearn": "scikit-learn", "wandb": "wandb", "yaml": "pyyaml",
    }
    for module, dist in pkgs.items():
        try:
            importlib.import_module(module)
            report("PASS", f"import {module}", md.version(dist))
        except Exception as e:  # noqa: BLE001
            report("FAIL", f"import {module}", repr(e))


def check_device() -> None:
    """Report the compute device (listing CUDA GPUs and memory) and run a small matmul on it."""
    import torch

    from spot.utils import get_device

    dev = get_device()
    if dev.type == "cuda":
        for i in range(torch.cuda.device_count()):
            p = torch.cuda.get_device_properties(i)
            report("PASS", f"gpu {i}", f"{p.name}, {p.total_memory / 1e9:.1f} GB")
        report("PASS", "device", f"cuda (CUDA {torch.version.cuda})")
    elif dev.type == "mps":
        report("WARN", "device", "mps (Apple GPU): fine for small tests; real training needs the CUDA cluster")
    else:
        report("WARN", "device", "cpu only: fine for small tests; real training needs the CUDA cluster")
    x = torch.randn(256, 256, device=dev)
    report("PASS", "tensor math on device", f"{(x @ x).sum().item():.3f}")


def check_config_and_seed() -> None:
    """Load the project config and check that set_seed makes torch.randn reproducible."""
    import torch

    from spot.utils import load_config, set_seed

    cfg = load_config()
    report("PASS", "config", f"CLIP={cfg['clip']['model']}/{cfg['clip']['pretrained']}, seed={cfg['seed']}")
    set_seed(cfg["seed"])
    a = torch.randn(5)
    set_seed(cfg["seed"])
    b = torch.randn(5)
    report("PASS" if torch.equal(a, b) else "FAIL", "seeding is reproducible")


def check_sinkhorn() -> None:
    """Tiny version of TODO 0.8: loss ~0 for identical clouds, >0 otherwise,
    and gradients flow back to the 'student' points."""
    import torch
    from geomloss import SamplesLoss

    torch.manual_seed(0)
    loss_fn = SamplesLoss("sinkhorn", p=2, blur=0.05, debias=True)
    teacher = torch.randn(64, 8)
    student = (torch.randn(64, 8) + 2.0).requires_grad_(True)
    same = loss_fn(teacher, teacher.clone()).item()
    diff = loss_fn(student, teacher)
    diff.backward()
    grad_ok = student.grad is not None and torch.isfinite(student.grad).all().item()
    ok = abs(same) < 1e-3 and diff.item() > 0.5 and grad_ok
    report("PASS" if ok else "FAIL", "sinkhorn divergence",
           f"identical={same:.2e}, shifted={diff.item():.3f}, grads finite={grad_ok}")


def check_accounts() -> None:
    """Only checks whether you are logged in; never prints tokens or usernames."""
    try:
        from huggingface_hub import get_token

        report("PASS" if get_token() else "WARN", "huggingface login",
               "logged in" if get_token() else "not logged in -> run: uv run hf auth login")
    except Exception as e:  # noqa: BLE001
        report("WARN", "huggingface login", repr(e))

    netrc = Path.home() / ".netrc"
    has_wandb = bool(os.environ.get("WANDB_API_KEY")) or (
        netrc.exists() and "api.wandb.ai" in netrc.read_text(errors="ignore"))
    report("PASS" if has_wandb else "WARN", "wandb login",
           "logged in" if has_wandb else "not logged in -> run: uv run wandb login")


def check_clip() -> None:
    """Load the configured CLIP model; check its embed dim and that a red image matches "red square" over "dog"."""
    import open_clip
    import torch

    from spot.utils import get_device, load_config

    cfg = load_config()["clip"]
    dev = get_device()
    model, _, preprocess = open_clip.create_model_and_transforms(cfg["model"], pretrained=cfg["pretrained"])
    tok = open_clip.get_tokenizer(cfg["model"])
    model = model.to(dev).eval()
    from PIL import Image

    img = preprocess(Image.new("RGB", (224, 224), (200, 30, 30))).unsqueeze(0).to(dev)
    with torch.no_grad():
        f_img = model.encode_image(img)
        f_txt = model.encode_text(tok(["a plain red square", "a photo of a dog"]).to(dev))
    f_img = f_img / f_img.norm(dim=-1, keepdim=True)
    f_txt = f_txt / f_txt.norm(dim=-1, keepdim=True)
    sims = (f_img @ f_txt.T).squeeze(0).tolist()
    dim_ok = f_img.shape[-1] == cfg["embed_dim"]
    report("PASS" if dim_ok else "FAIL", "clip embed dim", f"{f_img.shape[-1]} (expected {cfg['embed_dim']})")
    report("PASS" if sims[0] > sims[1] else "FAIL", "clip sanity",
           f"red image ~ 'red square' {sims[0]:.3f} vs 'dog' {sims[1]:.3f}")


def main() -> None:
    """Run all checks, print a summary, and exit 1 if any check failed."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--clip", action="store_true", help="download and test the CLIP model")
    args = ap.parse_args()

    check_python()
    check_packages()
    if "FAIL" in RESULTS:
        print("\nFix the failed imports first (run `uv sync`).")
        sys.exit(1)
    for check in (check_device, check_config_and_seed, check_sinkhorn, check_accounts):
        try:
            check()
        except Exception as e:  # noqa: BLE001
            report("FAIL", check.__name__, repr(e))
    if args.clip:
        try:
            check_clip()
        except Exception as e:  # noqa: BLE001
            report("FAIL", "check_clip", repr(e))

    n_fail, n_warn = RESULTS.count("FAIL"), RESULTS.count("WARN")
    print(f"\n{len(RESULTS)} checks: {n_fail} failed, {n_warn} warnings")
    sys.exit(1 if n_fail else 0)


if __name__ == "__main__":
    main()
