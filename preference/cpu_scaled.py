"""Extend the 18k Pick-a-Pic split to 60k, then compare reward heads on the same features."""
import argparse
import json
import os
import shutil
from pathlib import Path

from common import dataset
from cpu_full import full_cache
from evaluate import run
from prepare import prepare, TARGETS
from scaled_head import train_scaled
from siglip import fit

PARENT = Path("overnight-data")
PARENT_SHA = "ac833b05eb3c2fa1399d544120979ada68dda6800b453b9e15c320fabdd7681c"
DATA, OUT = Path("scaled-data"), Path("scaled-results")
SIZES = (60000, 1500, 2000)


def audit():
    parent, parent_sha = dataset(PARENT, (18000,1500,2000))
    splits, signature = dataset(DATA, SIZES)
    if parent_sha != PARENT_SHA or any(splits[s][:len(rows)] != rows for s,rows in parent.items()):
        raise ValueError("Parent dataset or split membership changed")
    images = {i for rows in splits.values() for row in rows for i in row["images"]}
    if any(not (DATA/"images"/(i+".jpg")).is_file() for i in images):
        raise ValueError("Missing source image")
    print("SCALED_DATA", json.dumps(dict(signature=signature, sizes=SIZES, distinct_images=len(images))), flush=True)
    return splits, signature


def prepare_data():
    if dataset(PARENT, (18000,1500,2000))[1] != PARENT_SHA:
        raise ValueError("Invalid parent data")
    (DATA/"images").mkdir(parents=True, exist_ok=True)
    for source in (PARENT/"images").glob("*.jpg"):
        dest = DATA/"images"/source.name
        if not dest.exists():
            os.link(source,dest)
    for receipt in PARENT.glob("*-of-*.json"):
        if not (DATA/receipt.name).exists():
            shutil.copyfile(receipt,DATA/receipt.name)
    prepare(DATA, dict(TARGETS, train=SIZES[0]))
    audit()


def train():
    splits, signature = audit()
    (OUT/"chunks").mkdir(parents=True, exist_ok=True)
    bf16 = "amx_bf16" in Path("/proc/cpuinfo").read_text()
    milestone = Path("scaled-18k")
    if not (milestone/"success").exists():
        parent, parent_sha = dataset(PARENT, (18000,1500,2000))
        print("SCALED_STAGE 18k intermediate model", flush=True)
        train_scaled(parent, parent_sha, Path("overnight-results/features.pt"), milestone,
                     epochs=4, eval_steps=100)
        (milestone/"success").touch()
    print("SCALED_STAGE 60k feature extraction and fresh training", flush=True)
    if not (OUT/"features.pt").is_file():
        full_cache(sum(splits.values(),[]), bf16, data=DATA, out=OUT, signature=signature,
                   previous_cache=Path("overnight-results/features.pt"), previous_signature=PARENT_SHA)
    train_scaled(splits, signature, OUT/"features.pt", OUT)
    fit(DATA, OUT, "cpu", SIZES, model_source="model", cpu_bf16=bf16)
    run(DATA, OUT/"report.json", OUT, None, SIZES, extra_models=[("scaled",OUT)])
    scores = json.loads((OUT/"report.json").read_text())["models"]
    print("SCALED_TEST", {k:v["accuracy"] for k,v in scores.items()}, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=["prepare","train","pilot"])
    stage = p.parse_args().stage
    if stage == "prepare":
        prepare_data()
    elif stage == "pilot":
        splits, sig = dataset(Path("pilot"), (1024,256,384))
        train_scaled(splits,sig,Path("results/features.pt"),Path("deep-preview"),epochs=4,eval_steps=8)
    else:
        train()
