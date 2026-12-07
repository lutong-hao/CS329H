"""SPOT-Diffusion package.

Machine-local storage: if configs/local.yaml exists (gitignored; see
configs/local.example.yaml) and sets `storage_root`, model and dataset caches
(Hugging Face, torch hub) go under <storage_root>/cache instead of ~/.cache.
This runs on `import spot`, before any Hugging Face library is imported.
"""

import os
from pathlib import Path

_LOCAL = Path(__file__).resolve().parents[1] / "configs" / "local.yaml"


def _use_local_storage() -> None:
    """Point HF_HOME and TORCH_HOME at <storage_root>/cache when configs/local.yaml sets storage_root."""
    if not _LOCAL.exists():
        return
    import yaml

    root = (yaml.safe_load(_LOCAL.read_text()) or {}).get("storage_root")
    if not root:
        return
    root = Path(root)
    if not root.is_dir():
        raise RuntimeError(f"storage_root {root} (from {_LOCAL}) is not available. Is the external drive "
                           "mounted? Refusing to fall back to the local disk.")
    cache = root / "cache"
    # setdefault: a cache path already exported in the shell still wins
    os.environ.setdefault("HF_HOME", str(cache / "huggingface"))
    os.environ.setdefault("TORCH_HOME", str(cache / "torch"))


_use_local_storage()
