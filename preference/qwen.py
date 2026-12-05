"""Single-image scalar rewards, batched independently, with language-only LoRA."""
import argparse
import json
import random
import time
from pathlib import Path

import torch
from peft import LoraConfig, get_peft_model
from torch import nn
from torch.nn import functional as F
from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

from common import batches, dataset, image, predictions, save

MODEL = "Qwen/Qwen3-VL-8B-Instruct"
REV = "0c351dd01ed87e9c1b53cbc748cba10e6187ff3b"


class Reward(nn.Module):
    def __init__(self):
        super().__init__()
        model = Qwen3VLForConditionalGeneration.from_pretrained(
            MODEL, revision=REV, dtype=torch.bfloat16, attn_implementation="sdpa").model
        model.requires_grad_(False)
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        targets = [name for name, _ in model.named_modules()
                   if name.startswith("language_model.") and name.endswith(("q_proj","k_proj","v_proj","o_proj"))]
        if not targets:
            raise RuntimeError("No language-attention targets matched")
        self.encoder = get_peft_model(model, LoraConfig(r=16,lora_alpha=32,lora_dropout=.05,
                                                        target_modules=targets, bias="none"))
        self.head = nn.Linear(model.config.text_config.hidden_size, 1, bias=False)
        self.processor = AutoProcessor.from_pretrained(MODEL, revision=REV)
        self.processor.tokenizer.padding_side = "right"

    def forward(self, root, rows):
        prompts, images = [], []
        for row in rows:
            message = [dict(role="user", content=[dict(type="image"),dict(type="text",
                       text="Assess how well this image satisfies the prompt and its visual quality. Prompt: " + row["prompt"])])]
            prompt = self.processor.apply_chat_template(message, tokenize=False, add_generation_prompt=True)
            for key in row["images"]:
                prompts.append(prompt)
                im = image(root, key)
                im.thumbnail((448,448))
                images.append(im)
        inputs = self.processor(text=prompts, images=images, padding=True, return_tensors="pt").to("cuda")
        encoded = self.encoder(**inputs, use_cache=False).last_hidden_state
        pos = inputs["attention_mask"].sum(-1) - 1
        scores = self.head(encoded[torch.arange(len(pos), device=pos.device), pos].float()).reshape(-1,2)
        if not torch.isfinite(scores).all():
            raise FloatingPointError("Nonfinite image rewards")
        return scores[:,0] - scores[:,1]


@torch.no_grad()
def evaluate(model, root, rows, micro):
    model.eval()
    z = torch.cat([model(root, b).cpu() for b in batches(rows,micro)])
    y = torch.tensor([r["label"] for r in rows], dtype=torch.float32)
    return F.binary_cross_entropy_with_logits(z,y).item(), z


def run(args):
    torch.manual_seed(329)
    rng = random.Random(329)
    splits, signature = dataset(args.data)
    rows = list(splits["train"])
    rng.shuffle(rows)
    smoke = args.mode == "smoke"
    if smoke:
        rows = rows[:128]
    out = args.output / args.mode
    out.mkdir(parents=True, exist_ok=True)
    if not smoke:
        bench = json.loads((args.output / "smoke" / "benchmark.json").read_text())
        if bench["manifest"] != signature or not bench["passed"]:
            raise ValueError("Run a successful smoke test on the same manifest first")
    model = Reward().cuda()
    adapters = [p for p in model.encoder.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW([{"params":adapters,"lr":1e-4},{"params":model.head.parameters(),"lr":1e-3}])
    if smoke:
        initial, _ = evaluate(model,args.data,rows,args.micro)
    best = float("inf")
    step = 0
    train_seconds = 0
    epoch_best = float("inf")
    for epoch in range(16 if smoke else 2):
        rng.shuffle(rows)
        for update in batches(rows,16):
            model.train()
            begin = time.perf_counter()
            optimizer.zero_grad(set_to_none=True)
            total = 0.
            for micro in batches(update,args.micro):
                z = model(args.data,micro)
                y = z.new_tensor([r["label"] for r in micro])
                loss = F.binary_cross_entropy_with_logits(z,y,reduction="sum") / len(update)
                loss.backward()
                total += loss.item()
            if step == 0 and not any(p.grad is not None and p.grad.abs().max().item() > 0 for p in adapters):
                raise RuntimeError("LoRA received no gradient")
            nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
            optimizer.step()
            torch.cuda.synchronize()
            step += 1
            train_seconds += time.perf_counter() - begin
            record = dict(step=step, epoch=epoch+1, loss=total, train_seconds=train_seconds)
            if not smoke and (step % 250 == 0 or update[-1] is rows[-1]):
                val_loss, _ = evaluate(model,args.data,splits["validation"],args.micro)
                record["validation_loss"] = val_loss
                if val_loss < best:
                    best = val_loss
                    from peft import get_peft_model_state_dict
                    save(out / "best.pt",dict(adapter=get_peft_model_state_dict(model.encoder),
                         head=model.head.state_dict(), step=step, validation_loss=best, revision=REV, manifest=signature))
                    model.encoder.peft_config["default"].save_pretrained(out)
            with (out / "curve.jsonl").open("a") as f:
                f.write(json.dumps(record)+"\n")
            print(json.dumps(record),flush=True)
        if not smoke:
            if val_loss >= epoch_best or val_loss > best:
                break
            epoch_best = val_loss
    if smoke:
        final, _ = evaluate(model,args.data,rows,args.micro)
        report = dict(passed=final < initial, initial_loss=initial, final_loss=final, manifest=signature,
                      steps=step, seconds_per_update=train_seconds/step, microbatch=args.micro,
                      projected_training_hours_per_epoch=train_seconds/step*750/3600,
                      peak_allocated_gib=torch.cuda.max_memory_allocated()/2**30)
        (out/"benchmark.json").write_text(json.dumps(report,indent=2))
        if not report["passed"]:
            raise RuntimeError("Smoke test loss did not decrease")
    else:
        from peft import set_peft_model_state_dict
        state = torch.load(out/"best.pt",weights_only=True)
        set_peft_model_state_dict(model.encoder,state["adapter"])
        model.head.load_state_dict(state["head"])
        for split in ["validation","test"]:
            begin = time.perf_counter()
            _, z = evaluate(model,args.data,splits[split],args.micro)
            print(split, "pairs/sec", len(z)/(time.perf_counter()-begin), flush=True)
            predictions(out/f"qwen-{split}.jsonl",splits[split],z,signature)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("mode",choices=["smoke","full"])
    p.add_argument("data",type=Path)
    p.add_argument("output",type=Path)
    p.add_argument("--micro",type=int,choices=[1,2],default=1)
    run(p.parse_args())
