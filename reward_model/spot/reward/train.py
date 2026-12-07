"""Shared helpers for training/evaluating reward heads on cached CLIP features."""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from spot.reward.model import bt_loss
from spot.utils.config import PILOT_FEATURES, require

Split = tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]  # f_a, f_b, f_text, y


def load_split_tensors(feat_dir: Path) -> tuple[dict[str, Split], int, pd.DataFrame]:
    """Cached features -> {split: (f_a, f_b, f_text, y)} as float32 tensors (raw, not normalized)."""
    feat_dir = Path(feat_dir)
    hint = ("run scripts/make_feature_subset.py first" if feat_dir.name == Path(PILOT_FEATURES).name
            else "run scripts/extract_clip_features.py first")
    require(*(feat_dir / f for f in ("image_features.npz", "text_features.npz", "pairs.parquet")), hint=hint)
    img = np.load(feat_dir / "image_features.npz")
    txt = np.load(feat_dir / "text_features.npz")
    # reorder the pair table to match the row order of the cached image features
    pairs = pd.read_parquet(feat_dir / "pairs.parquet").set_index("pair_id").loc[img["pair_id"]]
    row = {k: i for i, k in enumerate(txt["prompt_key"])}
    t_idx = np.array([row[k] for k in pairs["prompt_key"]])
    f_a = torch.from_numpy(img["f_a"].astype(np.float32))
    f_b = torch.from_numpy(img["f_b"].astype(np.float32))
    f_t = torch.from_numpy(txt["feats"][t_idx].astype(np.float32))
    y = torch.from_numpy(pairs["label"].to_numpy(np.float32))
    out = {}
    for s in ("train", "val", "test"):
        m = torch.from_numpy((pairs["split"] == s).to_numpy())
        out[s] = (f_a[m], f_b[m], f_t[m], y[m])
    return out, int(f_a.shape[1]), pairs.reset_index()


@torch.no_grad()
def evaluate(model: torch.nn.Module, data: Split, n_boot: int = 1000, seed: int = 0) -> dict:
    """Accuracy, log loss and (if n_boot > 0) a 95% bootstrap CI on accuracy."""
    model.eval()
    f_a, f_b, f_t, y = data
    logit = model(f_a, f_t) - model(f_b, f_t)
    loss = F.binary_cross_entropy_with_logits(logit, y).item()
    correct = ((logit > 0).float() == y).numpy()
    out = {"accuracy": float(correct.mean()), "log_loss": loss, "n": int(len(y))}
    if n_boot > 0 and len(correct) > 0:
        rng = np.random.default_rng(seed)
        boots = [correct[rng.integers(0, len(correct), len(correct))].mean() for _ in range(n_boot)]
        out["acc_ci95"] = [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))]
    return out


def train_head(model: torch.nn.Module, splits: dict[str, Split], rc: dict, seed: int,
               log: Callable[[str], None] = print) -> tuple[torch.nn.Module, dict]:
    """AdamW + Bradley–Terry loss, early-stopped on validation log loss."""
    f_a, f_b, f_t, y = splits["train"]
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                            lr=rc["lr"], weight_decay=rc["weight_decay"])
    best, best_loss, bad, history = copy.deepcopy(model.state_dict()), float("inf"), 0, []
    g = torch.Generator().manual_seed(seed)
    for epoch in range(rc["max_epochs"]):
        model.train()
        perm = torch.randperm(len(y), generator=g)
        for i in range(0, len(y), rc["batch_size"]):
            idx = perm[i: i + rc["batch_size"]]
            loss = bt_loss(model(f_a[idx], f_t[idx]), model(f_b[idx], f_t[idx]), y[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
        val = evaluate(model, splits["val"], n_boot=0)
        history.append({"epoch": epoch, "val_loss": val["log_loss"], "val_acc": val["accuracy"]})
        if val["log_loss"] < best_loss - 1e-4:  # small margin so float noise does not reset patience
            best, best_loss, bad = copy.deepcopy(model.state_dict()), val["log_loss"], 0
        else:
            bad += 1
            if bad >= rc["early_stop_patience"]:
                break
    log(f"    stopped after {len(history)} epochs; best val loss {best_loss:.4f}")
    model.load_state_dict(best)
    return model, {"epochs": len(history), "history": history}
