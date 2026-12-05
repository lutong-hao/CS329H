"""Train a residual SwiGLU preference head on frozen, paired SigLIP2 features."""
import json
import math
import time
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from common import predictions, save
from siglip import REV

ARCHITECTURE = dict(width=1536, gated_width=1664, blocks=5, dropout=0.15)

class GatedBlock(nn.Module):
    def __init__(self, width, hidden):
        super().__init__()
        self.norm = nn.RMSNorm(width)
        self.up = nn.Linear(width, 2 * hidden, bias=False)
        self.down = nn.Linear(hidden, width, bias=False)
        self.dropout = nn.Dropout(ARCHITECTURE["dropout"])

    def forward(self, x):
        gate, value = self.up(self.norm(x)).chunk(2, dim=-1)
        return x + self.dropout(self.down(F.silu(gate) * value))


class PreferenceHead(nn.Module):
    def __init__(self, embedding_dim):
        super().__init__()
        width = ARCHITECTURE["width"]
        self.input = nn.Linear(4 * embedding_dim, width)
        self.blocks = nn.Sequential(*(GatedBlock(width, ARCHITECTURE["gated_width"])
                                      for _ in range(ARCHITECTURE["blocks"])))
        self.output = nn.Sequential(nn.RMSNorm(width), nn.Linear(width, 1, bias=False))
        self.log_native_weight = nn.Parameter(torch.tensor(math.log(0.25)))
        nn.init.normal_(self.output[1].weight, std=0.002)

    def forward(self, image, prompt, native_scale):
        product = image * prompt
        features = torch.cat([F.layer_norm(v, (v.shape[-1],))
                              for v in (image, prompt, product, (image-prompt).abs())], dim=-1)
        residual = self.output(self.blocks(self.input(features))).flatten().float()
        return self.log_native_weight.exp() * native_scale * product.sum(-1) + residual


def train_scaled(splits, signature, features, out, *, epochs=12, batch_size=128, eval_steps=250):
    out.mkdir(exist_ok=True, parents=True)
    cache = torch.load(features, map_location="cpu", weights_only=True)
    if cache["manifest"] != signature or cache["revision"] != REV:
        raise ValueError("Unexpected frozen features")
    text, image = cache["text"], cache["image"]
    ti, ii = [{key:i for i,key in enumerate(cache[k])} for k in ("texts","images")]
    indices = {s:torch.tensor([[ti[r["prompt"]], ii[r["images"][0]], ii[r["images"][1]], r["label"]]
                               for r in rows]) for s, rows in splits.items()}
    torch.manual_seed(329)
    head = PreferenceHead(text.shape[-1])
    opt = torch.optim.AdamW([
        {"params":[p for p in head.parameters() if p.ndim >= 2], "weight_decay":.02},
        {"params":[p for p in head.parameters() if p.ndim < 2], "weight_decay":0.0},
    ], lr=1e-4)
    chunks = math.ceil(len(indices["train"])/batch_size)
    budget = epochs * chunks
    warmup = max(1, min(chunks, budget//20))
    use_bf16 = Path("/proc/cpuinfo").is_file() and "amx_bf16" in Path("/proc/cpuinfo").read_text()
    print(f"scaled head: {sum(p.numel() for p in head.parameters())} trainable parameters; "
          f"{len(indices['train'])} train pairs; bfloat16={use_bf16}", flush=True)

    def logits(batch):
        t, a, b, _ = batch.T
        with torch.autocast("cpu", dtype=torch.bfloat16, enabled=use_bf16):
            scores = head(image[torch.cat([a,b])], text[t].repeat(2,1), cache["native_scale"])
        left, right = scores.chunk(2)
        return left-right

    @torch.inference_mode()
    def evaluate(split):
        head.eval()
        return torch.cat([logits(batch) for batch in indices[split].split(batch_size)])

    latest, best_file = out / "scaled-last.pt", out / "scaled-best.pt"
    step, best, stale, history = 0, float("inf"), 0, []
    if latest.exists():
        resume = torch.load(latest, weights_only=True)
        if resume["manifest"] != signature or resume["revision"] != REV or resume.get("architecture") != ARCHITECTURE:
            raise ValueError("Incompatible training checkpoint")
        head.load_state_dict(resume["head"])
        opt.load_state_dict(resume["optimizer"])
        torch.set_rng_state(resume["rng"])
        step, best, stale, history = [resume[key] for key in ("step","best","stale","history")]
        print(f"Resuming at update {step}", flush=True)
    interval_loss, count = 0., 0
    patience = 3 * chunks
    while step < budget and stale < patience:
        epoch, first = divmod(step, chunks)
        shuffle = torch.Generator().manual_seed(329 + epoch)
        order = torch.randperm(len(indices["train"]), generator=shuffle).split(batch_size)
        for ix in order[first:]:
            head.train()
            progress = max(0, (step-warmup)/max(1,budget-warmup))
            lr = 1e-4 * min(1., (step+1)/warmup) * (.1+.9*(1+math.cos(math.pi*progress))/2)
            for group in opt.param_groups:
                group["lr"] = lr
            batch = indices["train"][ix]
            loss = F.binary_cross_entropy_with_logits(logits(batch), batch[:,3].float())
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(head.parameters(), 1.0, error_if_nonfinite=True)
            opt.step()
            step += 1
            interval_loss += loss.item()*len(ix)
            count += len(ix)
            if step % eval_steps and step % chunks:
                continue
            z = evaluate("validation")
            labels = indices["validation"][:,3].float()
            val = F.binary_cross_entropy_with_logits(z, labels).item()
            acc = torch.where(z==0, 0.5, ((z>0)==labels).float()).mean().item()
            if not math.isfinite(val):
                raise ValueError("Non-finite validation loss")
            entry = dict(epoch=round(step/chunks,3), step=step, time_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ",time.gmtime()),
                         train_loss=interval_loss/count, validation_loss=val, validation_accuracy=acc, lr=lr)
            print("SCALED_VALIDATION", json.dumps(entry), flush=True)
            if val < best:
                best, stale = val, 0
                save(best_file, dict(manifest=signature, revision=REV, architecture=ARCHITECTURE, head=head.state_dict(), metrics=entry))
            else:
                stale += step - (history[-1]["step"] if history else 0)
            history.append(entry)
            save(latest, dict(manifest=signature, revision=REV, architecture=ARCHITECTURE, head=head.state_dict(), optimizer=opt.state_dict(),
                              rng=torch.get_rng_state(), step=step, best=best, stale=stale, history=history))
            path = out / "scaled-curve.json"
            path.with_suffix(".tmp").write_text(json.dumps(history, indent=2))
            path.with_suffix(".tmp").replace(path)
            interval_loss, count = 0., 0
            if stale >= patience:
                break
    selected = torch.load(best_file, weights_only=True)
    head.load_state_dict(selected["head"])
    for split in ("validation", "test"):
        predictions(out / f"scaled-{split}.jsonl", splits[split], evaluate(split), signature)
    print("Selected checkpoint", json.dumps(selected["metrics"]), flush=True)
