"""Resume frozen feature extraction in chunks, then fit fresh full-data heads."""
import json
import time
from pathlib import Path

import torch
from transformers import AutoModel, AutoProcessor

from common import batches, dataset, save
from evaluate import run
from siglip import REV, encode_batch, fit

DATA = Path("data")
OUT = Path("full-results")
PILOT_SHA = "92f6974307823e206fe6da3ce7e9bf60df9667881041c77dd772911578ce5921"
FULL_SHA = "35b65fa4f96fd7353d9b0d75c76eb02ffbc7a0c433d14b6c514421ea1170495a"


@torch.inference_mode()
def full_cache(rows, bf16, *, data=DATA, out=OUT, signature=FULL_SHA,
               previous_cache=Path("results/features.pt"), previous_signature=PILOT_SHA):
    pilot = torch.load(previous_cache, map_location="cpu", weights_only=True)
    if pilot["manifest"] != previous_signature or pilot["revision"] != REV:
        raise ValueError("Previous feature cache has unexpected provenance")
    model = AutoModel.from_pretrained("model", local_files_only=True).eval()
    if bf16:
        model.to(dtype=torch.bfloat16)
    proc = AutoProcessor.from_pretrained("model", local_files_only=True)
    start = time.monotonic()
    result = dict(manifest=signature, revision=REV, native_scale=pilot["native_scale"])
    for kind, keys in [("text", sorted({r["prompt"] for r in rows})),
                       ("image", sorted({key for r in rows for key in r["images"]}))]:
        prior = dict(zip(pilot[kind+"s"], pilot[kind]))
        missing = [key for key in keys if key not in prior]
        print(f"Reusing {len(keys)-len(missing)} of {len(keys)} {kind} embeddings", flush=True)
        for i, chunk in enumerate(batches(missing, 256)):
            path = out / "chunks" / f"{kind}-{i:04}.pt"
            if path.exists():
                part = torch.load(path, map_location="cpu", weights_only=True)
                if part["keys"] != chunk or part["revision"] != REV or part["manifest"] != signature:
                    raise ValueError(f"Incompatible feature chunk {path}")
                vectors = part["vectors"]
            else:
                vectors = torch.cat([encode_batch(data, kind, batch, proc, model, "cpu", bf16)
                                     for batch in batches(chunk, 16)])
                if not torch.isfinite(vectors).all():
                    raise ValueError(f"Non-finite {kind} feature")
                save(path, dict(keys=chunk, vectors=vectors, manifest=signature, revision=REV))
            prior.update(zip(chunk, vectors))
            print(f"{kind} {min((i+1)*256,len(missing))}/{len(missing)} additional embeddings", flush=True)
        result[kind+"s"] = keys
        result[kind] = torch.stack([prior[k] for k in keys])
    result["extraction_seconds"] = time.monotonic()-start
    save(out / "features.pt", result)


if __name__ == "__main__":
    splits, signature = dataset(DATA)
    if signature != FULL_SHA:
        raise ValueError("Full manifest SHA mismatch")
    (OUT / "chunks").mkdir(exist_ok=True, parents=True)
    bf16 = "amx_bf16" in Path("/proc/cpuinfo").read_text()
    if not (OUT / "features.pt").exists():
        full_cache(sum(splits.values(), []), bf16)
    fit(DATA, OUT, "cpu", model_source="model", cpu_bf16=bf16)
    run(DATA, OUT / "report.json", OUT, None)
    report = json.loads((OUT / "report.json").read_text())
    print("FULL TEST RESULTS", {k:v["accuracy"] for k,v in report["models"].items()}, flush=True)
