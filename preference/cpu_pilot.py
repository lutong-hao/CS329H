"""Run the three SigLIP2 scoring rules on a reproducible subset of the full manifest."""
import argparse
import hashlib
import json
import random
import time
from pathlib import Path

SIZES = (1024, 256, 384)
SOURCE_SHA = "35b65fa4f96fd7353d9b0d75c76eb02ffbc7a0c433d14b6c514421ea1170495a"


def select(source, output):
    payload = source.read_bytes()
    if hashlib.sha256(payload).hexdigest() != SOURCE_SHA:
        raise ValueError("Full manifest SHA mismatch")
    rows = [json.loads(line) for line in payload.splitlines()]
    selected = []
    for split, n in zip(("train", "validation", "test"), SIZES):
        group = [r for r in rows if r["split"] == split]
        selected.extend(random.Random(f"cpu-pilot-329/{split}").sample(group, n))
    output.parent.mkdir(exist_ok=True, parents=True)
    output.write_text("".join(json.dumps(r, sort_keys=True)+"\n" for r in selected))
    return hashlib.sha256(output.read_bytes()).hexdigest()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("pilot", type=Path)
    parser.add_argument("results", type=Path)
    parser.add_argument("--model", required=True)
    args = parser.parse_args()
    from siglip import fit
    from evaluate import run
    expected = select(args.source / "manifest.jsonl", args.pilot / "manifest.jsonl")
    print("CPU pilot manifest", expected, flush=True)
    link = args.pilot / "images"
    if not link.exists():
        link.symlink_to((args.source / "images").resolve(), target_is_directory=True)
    bf16 = "amx_bf16" in Path("/proc/cpuinfo").read_text()
    print("Using CPU BF16" if bf16 else "Using CPU FP32", flush=True)
    fit(args.pilot, args.results, "cpu", SIZES, args.model, bf16)
    output = args.results / "report.json"
    run(args.pilot, output, args.results, None, SIZES)
    report = json.loads(output.read_text())
    print("TEST RESULTS", {k:v["accuracy"] for k,v in report["models"].items()}, flush=True)
    # A connected collector can copy artifacts before the startup script powers off.
    pending = args.results.parent / "collect-before-stop"
    if pending.exists():
        for _ in range(120):
            if not pending.exists():
                break
            time.sleep(1)
