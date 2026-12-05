"""Score the published 500-row Pick-a-Pic v2 validation_unique shard."""
import argparse
import hashlib
import io
import json
import time
from pathlib import Path
import unicodedata

import numpy as np
from PIL import Image, ImageOps
import pyarrow.parquet as pq
import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoProcessor

from attention import AttentionReward
from attention_large import LargeAttentionReward
from benchmark_metrics import interval
from siglip import REV

DATA_SHA256 = "7ad8aa39590fc73b55ddb340c701bf6ca4f6aa785524dc9d8a9631f974cf0939"
DATA_REVISION = "f602d48e244a68f04e9bcb6ca2a9ed5bcb578576"
COLUMNS = ["ranking_id", "caption", "has_label", "label_0", "label_1",
           "are_different", "image_0_uid", "image_1_uid", "jpg_0", "jpg_1"]


def digest(path):
    result = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def normalize(text):
    return " ".join(unicodedata.normalize("NFKC", text).split())


def open_image(blob):
    if isinstance(blob, dict):
        blob = blob["bytes"]
    with Image.open(io.BytesIO(blob)) as image:
        return ImageOps.exif_transpose(image).convert("RGB")


def pixel_hash(image):
    return hashlib.sha256(str(image.size).encode() + image.tobytes()).hexdigest()


def load_head(spec):
    path = Path(spec["checkpoint"])
    actual_hash = digest(path)
    if spec.get("sha256", actual_hash) != actual_hash:
        raise ValueError(f"Unexpected checkpoint hash for {path}")
    state = torch.load(path, weights_only=True, map_location="cpu", mmap=True)
    config = state.get("config")
    adapters = None
    if config is not None:
        assert config["encoder_revision"] == REV and config["encoder_frozen"]
        head = LargeAttentionReward(config["model"])
        manifest = config["manifest"]
        step = state["step"]
    else:
        assert state["revision"] == REV
        settings = state["settings"]
        architecture = settings["head"] if "adapters" in state else settings["config"]
        if "adapters" in state:
            adapters = settings["lora"], state["adapters"]
        head = LargeAttentionReward(architecture) if "latents" in architecture else AttentionReward()
        manifest = state["manifest"]
        step = state.get("step") or state.get("metrics", {}).get("step")
    head.load_state_dict(state["head"], strict=True)
    return head.eval().requires_grad_(False), {
        "checkpoint": str(path), "sha256": actual_hash, "step": step,
        "manifest": manifest, "head_parameters": sum(p.numel() for p in head.parameters()),
    }, adapters


def seen_cases(path, expected, cases):
    assert digest(path) == expected, f"Manifest hash mismatch: {path}"
    keys = {"prompt": {}, "uid": {}, "pixels": {}}
    for i, case in enumerate(cases):
        keys["prompt"].setdefault(case["model_prompt"].casefold(), set()).add(i)
        for kind in ("uid", "pixels"):
            for value in case[kind]:
                keys[kind].setdefault(value, set()).add(i)
    seen = dict(train=set(), validation=set())
    with Path(path).open() as stream:
        for line in stream:
            row = json.loads(line)
            if row["split"] not in seen:
                continue
            result = seen[row["split"]]
            result.update(keys["prompt"].get(normalize(row["prompt"]).casefold(), ()))
            for kind, values in (("uid", row["uids"]), ("pixels", row["images"])):
                for value in values:
                    result.update(keys[kind].get(value, ()))
    return seen


def metrics(cases, margins, subset):
    labels = np.array([case["label"] for case in cases])
    predictions = np.where(margins == 0, .5, (margins > 0).astype(float))
    credit = np.where(predictions == labels, 1., np.where((labels == .5) | (predictions == .5), .5, 0.))
    keep = np.array([case["are_different"] and case["label"] != .5 for case in cases])
    selected = sorted(subset)
    decisive = sorted(i for i in subset if keep[i])
    result = {"pairs": len(selected), "decisive_distinct_pairs": len(decisive)}
    if selected:
        result.update(tie_aware_accuracy=float(credit[selected].mean()),
                      tie_aware_ci95=interval([cases[i] for i in selected], credit[selected]))
    if decisive:
        result.update(decisive_distinct_accuracy=float(credit[decisive].mean()),
                      decisive_distinct_ci95=interval([cases[i] for i in decisive], credit[decisive]))
    return result


@torch.inference_mode()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shard", type=Path, required=True)
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--spec", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--threads", type=int, default=8)
    args = ap.parse_args()
    assert digest(args.shard) == DATA_SHA256
    args.out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(args.threads)
    spec = json.loads(args.spec.read_text())
    heads, provenance = {}, {}
    adapters = None
    for name, item in spec["heads"].items():
        heads[name], provenance[name], checkpoint_adapters = load_head(item)
        if checkpoint_adapters is not None:
            assert len(spec["heads"]) == 1, "Evaluate each adapted encoder separately"
            adapters = checkpoint_adapters
    print("LOADED", list(heads), flush=True)
    model = AutoModel.from_pretrained(args.model, local_files_only=True).eval().to(torch.bfloat16)
    processor_options = {"use_fast": False} if adapters is not None else {}
    proc = AutoProcessor.from_pretrained(args.model, local_files_only=True, **processor_options)
    if adapters is not None:
        from siglip_lora import install

        config, weights = adapters
        info = install(model, config)
        missing, unexpected = model.load_state_dict(weights, strict=False)
        assert not unexpected and not any("lora_" in key for key in missing)
        model.eval().requires_grad_(False)
        provenance[name]["adapter_parameters"] = info["trainable_parameters"]
    scale = float(model.logit_scale.exp().float())
    cases, margins = [], {name: [] for name in heads}
    if adapters is None:
        margins["SigLIP similarity"] = []
    started = time.monotonic()
    data = pq.ParquetFile(args.shard)
    for batch in data.iter_batches(batch_size=args.batch, columns=COLUMNS):
        rows = batch.to_pylist()
        assert all(row["label_0"] in (0., .5, 1.) and row["label_0"] + row["label_1"] == 1. for row in rows)
        prompts = [normalize(row["caption"]) for row in rows]
        pictures = [open_image(row[f"jpg_{side}"]) for side in (0, 1) for row in rows]
        for i, row in enumerate(rows):
            cases.append(dict(id=row["ranking_id"], model_prompt=prompts[i], label=row["label_0"],
                              are_different=row["are_different"], uid=[row["image_0_uid"], row["image_1_uid"]],
                              pixels=[pixel_hash(pictures[i]), pixel_hash(pictures[i + len(rows)])]))
        tok = proc(text=prompts, padding="max_length", truncation=True, max_length=64,
                   return_attention_mask=True, return_tensors="pt")
        px = proc(images=pictures, return_tensors="pt")["pixel_values"].bfloat16()
        with torch.autocast("cpu", dtype=torch.bfloat16, enabled=adapters is not None):
            text = model.text_model(input_ids=tok["input_ids"])
            image = model.vision_model(pixel_values=px)
        text_tokens = text.last_hidden_state.repeat(2, 1, 1)
        vision_tokens = image.last_hidden_state
        text_pooled = F.normalize(text.pooler_output.float(), dim=-1).repeat(2, 1)
        vision_pooled = F.normalize(image.pooler_output.float(), dim=-1)
        if adapters is None:
            text_tokens = text_tokens.float().half().float()
            vision_tokens = vision_tokens.float().half().float()
            text_pooled = text_pooled.half().float()
            vision_pooled = vision_pooled.half().float()
        mask = tok["attention_mask"].bool().repeat(2, 1)
        native = scale * (text_pooled * vision_pooled).sum(-1)
        values = {"SigLIP similarity": native} if adapters is None else {}
        with torch.autocast("cpu", dtype=torch.bfloat16):
            for name, head in heads.items():
                values[name] = head(text_tokens, mask, vision_tokens, native)
        for name, scores in values.items():
            assert torch.isfinite(scores).all()
            a, b = scores.float().chunk(2)
            margins[name].extend((a - b).tolist())
        if len(cases) % (8 * args.batch) == 0 or len(cases) == 500:
            print("SCORED", len(cases), round(time.monotonic() - started, 1), flush=True)
    assert len(cases) == len({case["id"] for case in cases}) == 500
    all_cases = set(range(len(cases)))
    audits = {sha: seen_cases(path, sha, cases) for sha, path in spec["manifests"].items()}
    common_clean = all_cases.difference(*(seen for audit in audits.values() for seen in audit.values()))
    report = dict(dataset="liuhuohuo2/pick-a-pic-v2", revision=DATA_REVISION, split="validation_unique",
                  sha256=DATA_SHA256, metric="1 for matching labels, 0.5 for exactly one tie, 0 otherwise. Exact score ties only; no threshold fitted.",
                  training_overlap="Union of normalized prompt, released image UID, and decoded RGB hash matches against training and checkpoint-selection validation.",
                  paired_comparisons=len(cases), human_ties=sum(c["label"] == .5 for c in cases),
                  not_distinct=sum(not c["are_different"] for c in cases), common_clean_pairs=len(common_clean), models={})
    for name, values in margins.items():
        values = np.asarray(values)
        item = dict(full=metrics(cases, values, all_cases), common_clean=metrics(cases, values, common_clean))
        if name in provenance:
            item.update(provenance[name])
            seen = audits[item["manifest"]]
            excluded = seen["train"] | seen["validation"]
            item.update(overlapping_pairs=len(excluded), training_overlap_pairs=len(seen["train"]),
                        selection_overlap_pairs=len(seen["validation"]), clean=metrics(cases, values, all_cases - excluded))
        report["models"][name] = item
    (args.out / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    with (args.out / "predictions.jsonl").open("w") as stream:
        for i, case in enumerate(cases):
            stream.write(json.dumps(dict(ranking_id=case["id"], label=case["label"], are_different=case["are_different"],
                                         common_clean=i in common_clean, margins={name: values[i] for name, values in margins.items()})) + "\n")
    print("COMPLETE", time.monotonic() - started, flush=True)


if __name__ == "__main__":
    main()
