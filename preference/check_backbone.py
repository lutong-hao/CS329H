"""Exercise real SigLIP2 weights on four training pairs before GPU provisioning."""
import argparse
import hashlib
import json
from pathlib import Path

import torch

from siglip import extract


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("data", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    receipts = sorted(args.data.glob("train-*.json"))
    rows = json.loads(receipts[0].read_text())[:4]
    signature = hashlib.sha256(json.dumps(rows,sort_keys=True).encode()).hexdigest()
    cache = extract(args.data, args.output, rows, signature, "cpu")
    ti = {k:i for i,k in enumerate(cache["texts"])}
    vi = {k:i for i,k in enumerate(cache["images"])}
    z = torch.stack([(cache["image"][vi[r["images"][0]]] - cache["image"][vi[r["images"][1]]])
                     @ cache["text"][ti[r["prompt"]]] for r in rows]) * cache["native_scale"]
    assert len(z) == 4 and torch.isfinite(z).all()
    print(json.dumps(dict(pairs=len(z),native_pair_logits=z.tolist(), embedding_width=cache["image"].shape[1])))
