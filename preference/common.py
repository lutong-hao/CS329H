import hashlib
import json
from pathlib import Path

import torch
from PIL import Image, ImageOps


def dataset(root, expected_sizes=(12000, 1500, 2000)):
    manifest = Path(root) / "manifest.jsonl"
    rows = [json.loads(line) for line in manifest.read_text().splitlines()]
    splits = {s: [r for r in rows if r["split"] == s] for s in ("train", "validation", "test")}
    if tuple(map(len, splits.values())) != tuple(expected_sizes):
        raise ValueError("Unexpected split sizes")
    if len({r["pair_id"] for r in rows}) != len(rows):
        raise ValueError("Duplicate pairs")
    for field in ["prompt_key", "images", "uids"]:
        seen = set()
        for group in splits.values():
            keys = {key for row in group for key in ([row[field]] if field == "prompt_key" else row[field])}
            if seen & keys:
                raise ValueError(f"{field} overlap")
            seen.update(keys)
    return splits, hashlib.sha256(manifest.read_bytes()).hexdigest()


def image(root, key):
    with Image.open(root / "images" / (key + ".jpg")) as original:
        return ImageOps.exif_transpose(original).convert("RGB")


def batches(items, size):
    for i in range(0, len(items), size):
        yield items[i:i + size]


def save(path, obj):
    stage = path.with_suffix(".tmp")
    torch.save(obj, stage)
    stage.replace(path)


def predictions(path, rows, logits, manifest):
    if len(rows) != len(logits) or not torch.isfinite(torch.as_tensor(logits)).all():
        raise ValueError("Incomplete or invalid predictions")
    stage = path.with_suffix(".tmp")
    with stage.open("w") as f:
        for row, score in zip(rows, logits):
            f.write(json.dumps(dict(pair_id=row["pair_id"], logit=float(score), manifest=manifest)) + "\n")
    stage.replace(path)
