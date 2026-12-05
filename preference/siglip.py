"""Cache frozen SigLIP2 features and fit the three matched scoring rules."""
import argparse
import json
import time
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F
from transformers import AutoModel, AutoProcessor

from common import batches, dataset, image, predictions, save

MODEL = "google/siglip2-so400m-patch16-384"
REV = "dd658faac399427308559e2c3ac1e99cbe43845d"


def encode_batch(root, kind, group, processor, model, device, cpu_bf16):
    if kind == "text":
        inputs = processor(text=group, padding="max_length", truncation=True, max_length=64, return_tensors="pt")
        embedding = model.get_text_features(**inputs.to(device))
    else:
        inputs = processor(images=[image(root, key) for key in group], return_tensors="pt")
        inputs = inputs.to(device)
        if cpu_bf16:
            inputs["pixel_values"] = inputs["pixel_values"].bfloat16()
        embedding = model.get_image_features(**inputs)
    return F.normalize(embedding.float(), dim=-1).cpu()


@torch.inference_mode()
def extract(root, output, rows, signature, device, model_source=MODEL, cpu_bf16=False):
    cache = output / "features.pt"
    if cache.exists():
        result = torch.load(cache, map_location="cpu", weights_only=True)
        if result["manifest"] != signature or result["revision"] != REV:
            raise ValueError("Incompatible cached features")
        return result
    processor = AutoProcessor.from_pretrained(model_source, revision=REV)
    model = AutoModel.from_pretrained(model_source, revision=REV).to(device).eval()
    if cpu_bf16:
        model.to(dtype=torch.bfloat16)
    texts = sorted({r["prompt"] for r in rows})
    images = sorted({key for r in rows for key in r["images"]})
    features = {}
    start = time.perf_counter()
    for kind, items in [("text", texts), ("image", images)]:
        chunks = []
        for index, group in enumerate(batches(items, 16)):
            chunks.append(encode_batch(root, kind, group, processor, model, device, cpu_bf16))
            if index % 8 == 0:
                print(f"Encoded {min((index+1)*16, len(items))}/{len(items)} {kind} inputs", flush=True)
        features[kind] = torch.cat(chunks)
    result = dict(texts=texts, images=images, **features, manifest=signature, revision=REV,
                  native_scale=model.logit_scale.exp().item(), extraction_seconds=time.perf_counter()-start)
    save(cache, result)
    return result


def fit(root, out, device, expected_sizes=(12000, 1500, 2000), model_source=MODEL, cpu_bf16=False,
        include_wide=False):
    torch.manual_seed(329)
    out.mkdir(parents=True, exist_ok=True)
    splits, signature = dataset(root, expected_sizes)
    cache = extract(root, out, sum(splits.values(), []), signature, device, model_source, cpu_bf16)
    lookup = [{key:i for i,key in enumerate(cache[kind])} for kind in ["texts", "images"]]
    text, visual = cache["text"].to(device), cache["image"].to(device)
    width = text.shape[1]
    indices = {s:torch.tensor([[lookup[0][r["prompt"]], *[lookup[1][k] for k in r["images"]], r["label"]]
                               for r in rows], device=device) for s, rows in splits.items()}

    def logits(head, batch):
        t, left, right, _ = batch.T
        prompt = text[t]
        def score(img):
            if head is None:
                return cache["native_scale"] * (img * prompt).sum(-1)
            return head(torch.cat((img, prompt, img*prompt, (img-prompt).abs()), -1)).flatten()
        return score(visual[left]) - score(visual[right])

    heads = [
        ("native", None), ("linear", nn.Linear(4*width, 1)),
        ("mlp", nn.Sequential(nn.Linear(4*width, 512), nn.GELU(), nn.Dropout(.1),
                              nn.Linear(512, 128), nn.GELU(), nn.Dropout(.1), nn.Linear(128, 1)))]
    if include_wide:
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(329)
            heads.append(("mlp-wide", nn.Sequential(
                nn.Linear(4*width, 1024), nn.GELU(), nn.Dropout(.1),
                nn.Linear(1024, 256), nn.GELU(), nn.Dropout(.1), nn.Linear(256, 1))))
    for name, head in heads:
        start = time.perf_counter()
        if head is not None:
            head.to(device)
            optimizer = torch.optim.AdamW(head.parameters(), lr=3e-4)
            best, stale = float("inf"), 0
            curves = []
            for epoch in range(20):
                head.train()
                losses = []
                for ix in torch.randperm(len(indices["train"]), device=device).split(128):
                    batch = indices["train"][ix]
                    loss = F.binary_cross_entropy_with_logits(logits(head,batch), batch[:,3].float())
                    optimizer.zero_grad()
                    loss.backward()
                    optimizer.step()
                    losses.append(loss.item())
                head.eval()
                with torch.no_grad():
                    val = indices["validation"]
                    val_loss = F.binary_cross_entropy_with_logits(logits(head,val),val[:,3].float()).item()
                curves.append(dict(epoch=epoch+1, train=sum(losses)/len(losses), validation=val_loss))
                if val_loss < best:
                    best, stale = val_loss, 0
                    save(out / f"{name}.pt", dict(head=head.state_dict(), manifest=signature, revision=REV))
                else:
                    stale += 1
                    if stale >= 3:
                        break
            (out / f"{name}-curve.json").write_text(json.dumps(curves, indent=2))
            head.load_state_dict(torch.load(out / f"{name}.pt", weights_only=True)["head"])
        train_seconds = time.perf_counter() - start
        with torch.no_grad():
            for split in ["validation","test"]:
                begin = time.perf_counter()
                z = torch.cat([logits(head,b).cpu() for b in indices[split].split(128)])
                elapsed = time.perf_counter() - begin
                predictions(out / f"{name}-{split}.jsonl",splits[split],z,signature)
        print(json.dumps(dict(model=name, train_seconds=train_seconds, extraction_seconds=cache["extraction_seconds"],
                              test_head_pairs_per_second=len(z)/elapsed)), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("data", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--device", default="cuda")
    args = p.parse_args()
    fit(args.data, args.output, args.device)
