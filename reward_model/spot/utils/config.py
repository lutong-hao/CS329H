"""Load the shared YAML config, with optional override files merged on top."""

from __future__ import annotations

import copy
import sys
from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = REPO_ROOT / "configs" / "base.yaml"

# Cached CLIP-L features: all 100k pairs, and the 30,570-pair pilot subset that the early experiments used
# (cut from the full set by scripts/make_feature_subset.py).
FULL_FEATURES = "data/features/pickapic"
PILOT_FEATURES = "data/features/pickapic_30k"


def _deep_merge(base: dict, override: dict) -> dict:
    """Recursively merge ``override`` into a copy of ``base``; override wins, nested dicts are merged."""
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


def resolve(p: str | Path) -> Path:
    """Return ``p`` as a Path, treating relative paths as relative to the repo root."""
    q = Path(p)
    return q if q.is_absolute() else REPO_ROOT / q


def require(*paths: str | Path, hint: str) -> None:
    """Exit with a readable error if any input file or folder is missing.

    ``hint`` names the step that creates the input (for example "run scripts/judge_scaling.py first"),
    so a missing prerequisite reads as an instruction instead of a stack trace.
    """
    missing = [str(resolve(p)) for p in paths if not resolve(p).exists()]
    if missing:
        sys.exit("error: missing input " + ", ".join(missing) + f"\n  -> {hint} (see README, 'Reproducing the paper').")
