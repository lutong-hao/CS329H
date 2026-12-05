"""Materialize deterministic prompt- and image-disjoint Pick-a-Pic v2 pairs."""
import argparse
import collections
import hashlib
import io
import json
import random
import re
import subprocess
import tempfile
import unicodedata
import urllib.request
from pathlib import Path

import pyarrow.parquet as pq
from PIL import Image, ImageOps

REPO = "liuhuohuo2/pick-a-pic-v2"
REV = "f602d48e244a68f04e9bcb6ca2a9ed5bcb578576"
SEED = 329
TARGETS = {"test": 2000, "validation": 1500, "train": 12000}
COLS = ["caption", "has_label", "label_0", "label_1", "model_0", "model_1",
        "image_0_uid", "image_1_uid", "jpg_0", "jpg_1"]


def digest(value):
    return hashlib.sha256(value).hexdigest()


def decoded_id(data):
    with Image.open(io.BytesIO(data)) as img:
        rgb = ImageOps.exif_transpose(img).convert("RGB")
        return digest(str(rgb.size).encode() + rgb.tobytes())


def prepare(root, targets=None):
    targets = TARGETS if targets is None else targets
    root.mkdir(parents=True, exist_ok=True)
    images = root / "images"
    images.mkdir(exist_ok=True)
    manifest = root / "manifest.jsonl"
    if manifest.exists():
        print("Existing manifest", digest(manifest.read_bytes()), flush=True)
        return
    url = f"https://huggingface.co/api/datasets/{REPO}/revision/{REV}"
    files = [entry["rfilename"] for entry in json.load(urllib.request.urlopen(url))["siblings"]]
    owners, pairs, rows = {}, set(), []
    prompt_counts = collections.Counter()
    for split, target in targets.items():
        rng = random.Random(f"{SEED}/{split}")
        shards = sorted(f for f in files if re.fullmatch(rf"data/{split}-.*\.parquet", f))
        rng.shuffle(shards)
        before = len(rows)
        # A shard transaction records its rows and completion marker together.
        for shard in shards:
            if len(rows) - before >= target:
                break
            receipt = root / (Path(shard).stem + ".json")
            if receipt.exists():
                selected = json.loads(receipt.read_text())
            else:
                selected = None
            def record(row):
                for key in row["keys"]:
                    owners[key] = split
                pairs.add(tuple(sorted(row["images"])))
                prompt_counts[row["prompt_key"]] += 1
                rows.append(row)
            if selected is not None:
                for row in selected:
                    record(row)
                continue
            print("Fetching", shard, flush=True)
            with tempfile.NamedTemporaryFile(dir=root, suffix=".parquet") as tmp:
                subprocess.run(["curl", "-fLsS", "--retry", "5", "--retry-all-errors",
                                "--max-time", "300", "-o", tmp.name,
                                f"https://huggingface.co/datasets/{REPO}/resolve/{REV}/{shard}"], check=True)
                parquet = pq.ParquetFile(tmp.name)
                selected = []
                for batch in parquet.iter_batches(batch_size=12, columns=COLS):
                    for raw in batch.to_pylist():
                        labels = raw["label_0"], raw["label_1"]
                        if not raw["has_label"] or labels not in [(0, 1), (1, 0)]:
                            continue
                        caption = " ".join(unicodedata.normalize("NFKC", raw["caption"] or "").split())
                        key = caption.casefold()
                        ids = [raw[f"image_{i}_uid"] for i in range(2)]
                        if not key or not all(ids) or ids[0] == ids[1]:
                            continue
                        keys = ["prompt/" + key, *["uid/" + uid for uid in ids]]
                        if prompt_counts[key] >= (2 if split == "train" else 32):
                            continue
                        if any(owners.get(k, split) != split for k in keys):
                            continue
                        blobs = [raw["jpg_0"], raw["jpg_1"]]
                        try:
                            hashes = [decoded_id(blob) for blob in blobs]
                        except (OSError, ValueError, TypeError, Image.DecompressionBombError):
                            continue
                        keys += ["pixels/" + h for h in hashes]
                        pair = tuple(sorted(hashes))
                        if pair in pairs or hashes[0] == hashes[1] or any(owners.get(k, split) != split for k in keys):
                            continue
                        for h, blob in zip(hashes, blobs):
                            path = images / (h + ".jpg")
                            if not path.exists():
                                stage = path.with_suffix(".tmp")
                                stage.write_bytes(blob)
                                stage.replace(path)
                        row = dict(split=split, prompt=caption, prompt_key=key, images=hashes,
                                   uids=ids, label=int(labels[0]), generators=[raw["model_0"], raw["model_1"]],
                                   pair_id=digest("|".join(pair).encode()), keys=keys, shard=shard)
                        selected.append(row)
                        record(row)
                        if len(rows) - before >= target:
                            break
                    if len(rows) - before >= target:
                        break
            stage = receipt.with_suffix(".tmp")
            stage.write_text(json.dumps(selected))
            stage.replace(receipt)
            print(split, len(rows) - before, "/", target, flush=True)
        if len(rows) - before != target:
            raise RuntimeError(f"{split} exhausted at {len(rows) - before}/{target}")
    stage = manifest.with_suffix(".tmp")
    with stage.open("w") as out:
        for row in rows:
            print(json.dumps({k:v for k,v in row.items() if k != "keys"}, sort_keys=True), file=out)
    stage.replace(manifest)
    print("Manifest", digest(manifest.read_bytes()), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    prepare(parser.parse_args().output)
