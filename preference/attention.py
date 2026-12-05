"""Text-token cross-attention to frozen SigLIP2 image patches."""
import argparse
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from transformers import AutoModel, AutoProcessor

from common import batches, dataset, image, predictions, save
from evaluate import run
from siglip import REV, fit

SIZES = (18000, 1500, 2000)
SIGNATURE = "ac833b05eb3c2fa1399d544120979ada68dda6800b453b9e15c320fabdd7681c"
CONFIG = dict(width=256, heads=8, blocks=3, feedforward=768, dropout=0.1, patches=576, text_tokens=64)


def write_json(path, value):
    stage = path.with_suffix(".tmp")
    stage.write_text(json.dumps(value, indent=2))
    stage.replace(path)


class CrossBlock(nn.Module):
    def __init__(self):
        super().__init__()
        width = CONFIG["width"]
        self.norm = nn.LayerNorm(width)
        self.cross = nn.MultiheadAttention(width, CONFIG["heads"], dropout=CONFIG["dropout"], batch_first=True)
        self.ffnorm = nn.LayerNorm(width)
        self.up = nn.Linear(width, CONFIG["feedforward"] * 2)
        self.down = nn.Linear(CONFIG["feedforward"], width)
        self.drop = nn.Dropout(CONFIG["dropout"])

    def forward(self, text, visual):
        q = self.norm(text)
        attended = self.cross(q, visual, visual, need_weights=False)[0]
        text = text + self.drop(attended)
        gate, value = self.up(self.ffnorm(text)).chunk(2, -1)
        return text + self.drop(self.down(F.silu(gate) * value))


class AttentionReward(nn.Module):
    def __init__(self, text_width=1152, image_width=1152):
        super().__init__()
        width = CONFIG["width"]
        self.text_projection = nn.Sequential(nn.LayerNorm(text_width), nn.Linear(text_width, width))
        self.image_projection = nn.Sequential(nn.LayerNorm(image_width), nn.Linear(image_width, width))
        self.blocks = nn.ModuleList([CrossBlock() for _ in range(CONFIG["blocks"])])
        self.output = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 1))
        self.log_native_weight = nn.Parameter(torch.tensor(math.log(.25)))
        nn.init.normal_(self.output[-1].weight, std=.002)
        nn.init.zeros_(self.output[-1].bias)

    def forward(self, text, mask, visual, native):
        visual = self.image_projection(visual)
        text = self.text_projection(text)
        for block in self.blocks:
            text = block(text, visual)
        weights = mask.to(text.dtype).unsqueeze(-1)
        pooled = (text * weights).sum(1) / weights.sum(1).clamp_min(1)
        return self.output(pooled).flatten().float() + self.log_native_weight.exp() * native.float()


class TokenCache:
    def __init__(self, root, rows, signature):
        self.root = root
        root.mkdir(parents=True, exist_ok=True)
        self.texts = sorted({r["prompt"] for r in rows})
        self.images = sorted({key for r in rows for key in r["images"]})
        info = dict(manifest=signature, revision=REV, config=CONFIG, texts=self.texts, images=self.images)
        meta = root / "index.json"
        if meta.exists() and json.loads(meta.read_text()) != info:
            raise ValueError("Token cache provenance mismatch")
        write_json(meta, info)
        self.arrays = {}
        shapes = {
            "text": (len(self.texts), 64, 1152), "image": (len(self.images), 576, 1152),
            "mask": (len(self.texts), 64),
            "text_pooled": (len(self.texts), 1152), "image_pooled": (len(self.images), 1152),
            "text_done": (len(self.texts),), "image_done": (len(self.images),),
        }
        for name, shape in shapes.items():
            path = root / (name+".npy")
            if path.exists():
                array = np.load(path, mmap_mode="r+")
                if array.shape != shape:
                    raise ValueError("Unexpected cache shape")
            else:
                dtype = np.uint8 if name == "mask" or name.endswith("_done") else np.float16
                array = np.lib.format.open_memmap(path, mode="w+", dtype=dtype, shape=shape)
            self.arrays[name] = array
        self.lookup = [{key:i for i,key in enumerate(items)} for items in (self.texts,self.images)]

    def extract(self, data, requested, model_source, bf16):
        previous_threads = torch.get_num_threads()
        threads = int(os.environ.get("ATTENTION_EXTRACTION_THREADS", str(previous_threads)))
        if threads < 1:
            raise ValueError("ATTENTION_EXTRACTION_THREADS must be positive")
        try:
            torch.set_num_threads(threads)
            print("ATTENTION_EXTRACTION_THREADS", threads, flush=True)
            self._extract(data, requested, model_source, bf16)
        finally:
            torch.set_num_threads(previous_threads)

    @torch.inference_mode()
    def _extract(self, data, requested, model_source, bf16):
        todo = [(kind, keys, [self.lookup[i][key] for key in keys])
                for i,(kind,keys) in enumerate([
                    ("text", sorted({r["prompt"] for r in requested})),
                    ("image", sorted({k for r in requested for k in r["images"]})),
                ])]
        if all(self.arrays[kind+"_done"][ids].all() for kind,_,ids in todo):
            return
        model = AutoModel.from_pretrained(model_source, local_files_only=True).eval()
        if bf16:
            model.to(torch.bfloat16)
        processor = AutoProcessor.from_pretrained(model_source, local_files_only=True)
        write_json(self.root/"scale.json", {"native_scale": model.logit_scale.exp().float().item()})
        for kind, keys, ids in todo:
            pending = [(key,idx) for key,idx in zip(keys,ids) if not self.arrays[kind+"_done"][idx]]
            completed = 0
            for group in batches(pending, 8):
                values, ix = zip(*group)
                if kind == "text":
                    inputs = processor(text=list(values), padding="max_length", truncation=True, max_length=64,
                                       return_attention_mask=True, return_tensors="pt")
                    # Preserve SigLIP's pretrained encoder padding convention. Mask the reward pooling separately.
                    encoded = model.text_model(input_ids=inputs["input_ids"])
                    mask = inputs["attention_mask"].numpy()
                    self.arrays["mask"][list(ix)] = mask
                    self.arrays["mask"].flush()
                else:
                    inputs = processor(images=[image(data,k) for k in values], return_tensors="pt")
                    pixels = inputs["pixel_values"].bfloat16() if bf16 else inputs["pixel_values"]
                    encoded = model.vision_model(pixel_values=pixels)
                tokens = encoded.last_hidden_state.float()
                pooled = F.normalize(encoded.pooler_output.float(),dim=-1)
                if not torch.isfinite(tokens).all() or not torch.isfinite(pooled).all():
                    raise ValueError("Invalid encoder features")
                self.arrays[kind][list(ix)] = tokens.numpy().astype(np.float16)
                self.arrays[kind+"_pooled"][list(ix)] = pooled.numpy().astype(np.float16)
                self.arrays[kind].flush()
                self.arrays[kind+"_pooled"].flush()
                self.arrays[kind+"_done"][list(ix)] = 1
                self.arrays[kind+"_done"].flush()
                completed += len(group)
                if completed % 128 == 0 or completed == len(pending):
                    print("ATTENTION_FEATURES", kind, completed, "/", len(pending), flush=True)
        del model

    def indices(self, rows):
        text, visual = self.lookup
        return torch.tensor([[text[r["prompt"]],visual[r["images"][0]],visual[r["images"][1]],r["label"]]
                             for r in rows],dtype=torch.long)

    def batch(self, indices):
        t, left, right, labels = indices.T.numpy()
        t = np.concatenate([t,t])
        v = np.concatenate([left,right])
        if not self.arrays["text_done"][t].all() or not self.arrays["image_done"][v].all():
            raise ValueError("Batch contains unfinished token features")
        def take(kind, ix):
            return torch.from_numpy(np.array(self.arrays[kind][ix],copy=True)).float()
        scale = json.loads((self.root/"scale.json").read_text())["native_scale"]
        native = scale*(take("text_pooled",t)*take("image_pooled",v)).sum(-1)
        return take("text",t),take("mask",t).bool(),take("image",v),native,torch.from_numpy(labels).float()

    def pooled_cache(self, out, signature):
        scale = json.loads((self.root/"scale.json").read_text())["native_scale"]
        save(out/"features.pt",dict(texts=self.texts,images=self.images,
            text=torch.from_numpy(np.array(self.arrays["text_pooled"],copy=True)).float(),
            image=torch.from_numpy(np.array(self.arrays["image_pooled"],copy=True)).float(),
            manifest=signature,revision=REV,native_scale=scale,extraction_seconds=0.))


def train(cache, splits, signature, out, bf16, *, epochs=8, microbatch=8, accumulation=8, eval_every=100):
    out.mkdir(parents=True,exist_ok=True)
    indices = {key:cache.indices(rows) for key,rows in splits.items()}
    torch.manual_seed(329)
    head = AttentionReward()
    optimizer = torch.optim.AdamW([
        dict(params=[p for p in head.parameters() if p.ndim>=2],weight_decay=.02),
        dict(params=[p for p in head.parameters() if p.ndim<2],weight_decay=0.)
    ],lr=1e-4)
    group_size = microbatch*accumulation
    steps_per_epoch = math.ceil(len(indices["train"])/group_size)
    max_steps = epochs*steps_per_epoch
    settings = dict(config=CONFIG,epochs=epochs,microbatch=microbatch,accumulation=accumulation,eval_every=eval_every)
    print("ATTENTION_TRAIN",json.dumps(dict(parameters=sum(p.numel() for p in head.parameters()),pairs=len(indices["train"]),**settings)),flush=True)
    step,best,stale,history = 0,float("inf"),0,[]
    latest = out/"attention-last.pt"
    if latest.exists():
        state = torch.load(latest,weights_only=True)
        if state["manifest"]!=signature or state["revision"]!=REV or state["settings"]!=settings:
            raise ValueError("Incompatible attention training checkpoint")
        head.load_state_dict(state["head"])
        optimizer.load_state_dict(state["optimizer"])
        torch.set_rng_state(state["rng"])
        step,best,stale,history = [state[k] for k in ("step","best","stale","history")]

    def logits(batch):
        text,mask,visual,native,label = cache.batch(batch)
        with torch.autocast("cpu",dtype=torch.bfloat16,enabled=bf16):
            scores=head(text,mask,visual,native)
        a,b=scores.chunk(2)
        return a-b,label

    @torch.inference_mode()
    def evaluate(split):
        head.eval()
        return torch.cat([logits(batch)[0] for batch in indices[split].split(microbatch)])

    total_loss,n = 0.,0
    while step<max_steps and stale<3*steps_per_epoch:
        epoch,offset=divmod(step,steps_per_epoch)
        generator=torch.Generator().manual_seed(329+epoch)
        groups=torch.randperm(len(indices["train"]),generator=generator).split(group_size)
        for group in groups[offset:]:
            head.train()
            warmup=max(1,max_steps//20)
            progress=max(0,(step-warmup)/max(1,max_steps-warmup))
            lr=1e-4*min(1.,(step+1)/warmup)*(.1+.9*(1+math.cos(math.pi*progress))/2)
            for pg in optimizer.param_groups:
                pg["lr"]=lr
            optimizer.zero_grad(set_to_none=True)
            for ix in group.split(microbatch):
                z,y=logits(indices["train"][ix])
                loss=F.binary_cross_entropy_with_logits(z,y)
                (loss*len(ix)/len(group)).backward()
                total_loss+=loss.item()*len(ix)
                n+=len(ix)
            grad=nn.utils.clip_grad_norm_(head.parameters(),1.,error_if_nonfinite=True)
            optimizer.step()
            step+=1
            if step%10==0:
                print("ATTENTION_STEP",step,"/",max_steps,"train_loss",round(total_loss/n,5),flush=True)
            if step%eval_every and step%steps_per_epoch:
                continue
            z=evaluate("validation")
            labels=indices["validation"][:,3].float()
            val=F.binary_cross_entropy_with_logits(z,labels).item()
            if not math.isfinite(val):
                raise ValueError("Invalid validation loss")
            entry=dict(step=step,epoch=step/steps_per_epoch,train_loss=total_loss/n,validation_loss=val,
                       validation_accuracy=torch.where(z==0,.5,((z>0)==labels).float()).mean().item(),
                       lr=lr,gradient_norm=float(grad),utc=time.strftime("%Y-%m-%dT%H:%M:%SZ",time.gmtime()))
            if val<best:
                best,stale=val,0
                save(out/"attention-best.pt",dict(head=head.state_dict(),manifest=signature,revision=REV,settings=settings,metrics=entry))
            else:
                stale+=step-(history[-1]["step"] if history else 0)
            history.append(entry)
            save(latest,dict(head=head.state_dict(),optimizer=optimizer.state_dict(),rng=torch.get_rng_state(),
                            manifest=signature,revision=REV,settings=settings,step=step,best=best,stale=stale,history=history))
            write_json(out/"attention-curve.json",history)
            print("ATTENTION_VALIDATION",json.dumps(entry),flush=True)
            total_loss,n=0.,0
            if stale>=3*steps_per_epoch:
                break
    best_state=torch.load(out/"attention-best.pt",weights_only=True)
    head.load_state_dict(best_state["head"])
    for split in ("validation","test"):
        predictions(out/f"attention-{split}.jsonl",splits[split],evaluate(split),signature)
    print("ATTENTION_SELECTED",json.dumps(best_state["metrics"]),flush=True)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--smoke",action="store_true")
    args=parser.parse_args()
    data=Path("overnight-data")
    splits,signature=dataset(data,SIZES)
    if signature!=SIGNATURE:
        raise ValueError("18k manifest changed")
    bf16="amx_bf16" in Path("/proc/cpuinfo").read_text()
    if args.smoke:
        splits={k:v[:n] for (k,v),n in zip(splits.items(),(8,4,4))}
        signature="smoke-"+signature
        cache=TokenCache(Path("attention-smoke-cache"),sum(splits.values(),[]),signature)
        cache.extract(data,sum(splits.values(),[]),"model",bf16)
        train(cache,splits,signature,Path("attention-smoke"),bf16,epochs=1,microbatch=2,accumulation=2,eval_every=1)
        print("ATTENTION_SMOKE_SUCCESS",flush=True)
        return
    cache=TokenCache(Path("attention-cache"),sum(splits.values(),[]),signature)
    # Produce early learning curves using the exact original pilot membership.
    from cpu_pilot import select,SIZES as PILOT_SIZES
    pilot=Path("attention-pilot-data")
    select(Path("data/manifest.jsonl"),pilot/"manifest.jsonl")
    pilot_splits,pilot_sha=dataset(pilot,PILOT_SIZES)
    out=Path("attention-pilot")
    if not (out/"success").exists():
        cache.extract(data,sum(pilot_splits.values(),[]),"model",bf16)
        train(cache,pilot_splits,pilot_sha,out,bf16,epochs=4,eval_every=8)
        run(pilot,out/"report.json",None,None,PILOT_SIZES,extra_models=[("attention",out)])
        (out/"success").touch()
    out=Path("attention-results")
    out.mkdir(exist_ok=True)
    cache.extract(data,sum(splits.values(),[]),"model",bf16)
    train(cache,splits,signature,out,bf16)
    cache.pooled_cache(out,signature)
    fit(data,out,"cpu",SIZES,model_source="model",cpu_bf16=bf16)
    run(data,out/"report.json",out,None,SIZES,extra_models=[("attention",out)])
    (out/"success").touch()
    print("ATTENTION_COMPLETE", (out/"report.json").read_text(),flush=True)


if __name__=="__main__":
    main()
