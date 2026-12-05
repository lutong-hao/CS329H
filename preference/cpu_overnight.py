"""Extend the 12k training split and reuse its frozen features for a width comparison."""
import argparse
import json
import os
import shutil
from pathlib import Path

from common import dataset
from cpu_full import FULL_SHA, full_cache
from evaluate import run
from prepare import TARGETS, prepare
from siglip import fit

BASE = Path("data")
DATA = Path("overnight-data")
OUT = Path("overnight-results")
SIZES = (18000, 1500, 2000)


def audit():
    original, base_hash = dataset(BASE)
    expanded, signature = dataset(DATA, SIZES)
    if base_hash != FULL_SHA or any(
        expanded[split][:len(rows)] != rows for split, rows in original.items()
    ):
        raise ValueError("Expanded data must retain the original train pairs, validation set and test set")
    items = sum(expanded.values(), [])
    images = {key for row in items for key in row["images"]}
    if any(not (DATA / "images" / (key + ".jpg")).is_file() for key in images):
        raise ValueError("Missing image in expanded data")
    print(f"Audited {SIZES} pairs and {len(images)} distinct images, manifest {signature}", flush=True)
    return items, signature


def prepare_expansion():
    if dataset(BASE)[1] != FULL_SHA:
        raise ValueError("Unexpected original manifest")
    DATA.mkdir(exist_ok=True)
    # Hard links keep the original photo files while using a separate image directory.
    images = DATA / "images"
    images.mkdir(exist_ok=True)
    for source in (BASE / "images").glob("*.jpg"):
        dest = images / source.name
        if not dest.exists():
            os.link(source, dest)
    for receipt in BASE.glob("*-of-*.json"):
        if not (DATA / receipt.name).exists():
            shutil.copyfile(receipt, DATA / receipt.name)
    prepare(DATA, dict(TARGETS, train=SIZES[0]))
    audit()


def train():
    if not Path("full-results/success").exists():
        raise RuntimeError("The 12k run must finish successfully first")
    rows, signature = audit()
    (OUT / "chunks").mkdir(parents=True, exist_ok=True)
    bf16 = "amx_bf16" in Path("/proc/cpuinfo").read_text()
    if not (OUT / "features.pt").exists():
        full_cache(rows, bf16, data=DATA, out=OUT, signature=signature,
                   previous_cache=Path("full-results/features.pt"), previous_signature=FULL_SHA)
    fit(DATA, OUT, "cpu", SIZES, model_source="model", cpu_bf16=bf16, include_wide=True)
    run(DATA, OUT / "report.json", OUT, None, SIZES, include_wide=True)
    scores = json.loads((OUT / "report.json").read_text())["models"]
    print("OVERNIGHT TEST RESULTS", {k:v["accuracy"] for k,v in scores.items()}, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("step", choices=["prepare", "train"])
    if parser.parse_args().step == "prepare":
        prepare_expansion()
    else:
        train()
