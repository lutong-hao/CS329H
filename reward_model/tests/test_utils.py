from pathlib import Path

import torch

from spot.utils import load_config, make_generator, set_seed
from spot.utils.config import REPO_ROOT


def test_base_config_loads_and_resolves_paths():
    cfg = load_config()
    assert cfg["clip"]["model"] == "ViT-L-14-quickgelu"
    assert Path(cfg["paths"]["data_dir"]).is_absolute()
    assert cfg["paths"]["data_dir"] == str(REPO_ROOT / "data")
    split = cfg["data"]["split"]
    assert abs(split["train"] + split["val"] + split["test"] - 1.0) < 1e-9


def test_override_file_merges_deeply(tmp_path):
    override = tmp_path / "exp.yaml"
    override.write_text("seed: 7\nclip:\n  feature_dtype: float32\n")
    cfg = load_config(REPO_ROOT / "configs" / "base.yaml", override)
    assert cfg["seed"] == 7
    assert cfg["clip"]["feature_dtype"] == "float32"
    assert cfg["clip"]["model"] == "ViT-L-14-quickgelu"  # untouched keys survive


def test_set_seed_is_reproducible():
    set_seed(123)
    a = torch.randn(10)
    set_seed(123)
    b = torch.randn(10)
    assert torch.equal(a, b)


def test_same_seed_gives_same_noise():
    # Needed for R_perp: original and adapted student must start from identical noise.
    n1 = torch.randn(4, 4, generator=make_generator(5))
    n2 = torch.randn(4, 4, generator=make_generator(5))
    assert torch.equal(n1, n2)


def test_resolve_is_repo_relative():
    from spot.utils import resolve

    assert resolve("data/x") == REPO_ROOT / "data/x"
    assert resolve("/tmp/abs") == Path("/tmp/abs")


def test_require_exits_with_hint(tmp_path):
    import pytest

    from spot.utils import require

    require(tmp_path, hint="unused")  # existing path: no error
    with pytest.raises(SystemExit, match="run make_it.py first"):
        require(tmp_path / "missing.npz", hint="run make_it.py first")
