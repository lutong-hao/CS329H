"""Load the shared YAML config, with optional override files merged on top."""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = REPO_ROOT / "configs" / "base.yaml"


def _deep_merge(base: dict, override: dict) -> dict:
    out = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _deep_merge(out[key], value)
        else:
            out[key] = copy.deepcopy(value)
    return out


def load_config(*paths: str | Path) -> dict[str, Any]:
    """Load ``configs/base.yaml`` (or the given files) and merge left to right.

    Relative paths under ``paths:`` are resolved against the repo root, so
    scripts work no matter which folder they are run from.
    """
    files = [Path(p) for p in paths] or [DEFAULT_CONFIG]
    cfg: dict[str, Any] = {}
    for f in files:
        with open(f) as fh:
            cfg = _deep_merge(cfg, yaml.safe_load(fh) or {})

    for name, value in cfg.get("paths", {}).items():
        p = Path(value)
        cfg["paths"][name] = str(p if p.is_absolute() else REPO_ROOT / p)
    return cfg
