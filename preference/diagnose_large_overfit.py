"""Isolated fixed-training-subset memorization check, not a validation benchmark."""
import argparse
import gc
import hashlib
import json
import random
import signal
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoProcessor

from attention_large import LargeAttentionReward, CONFIG
from common import image, save
from siglip_lora import install, adapter_state


def write(path, obj):
    stage = path.with_suffix('.tmp')
    stage.write_text(json.dumps(obj, indent=2) + '\n')
    stage.replace(path)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--root', type=Path, default=Path('/opt/siglip-attention'))
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--deadline', type=float, required=True)
    p.add_argument('--smoke', action='store_true')
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(2)
    torch.manual_seed(32924)
    data = a.root / 'large-attention-v1/data'
    manifest = data / 'manifest.jsonl'
    rows = [json.loads(line) for line in manifest.read_text().splitlines()]
    train = [r for r in rows if r['split'] == 'train']
    random.Random(32924).shuffle(train)
    count = 2 if a.smoke else 32
    selected, prompts, images, counts = [], set(), set(), {0: 0, 1: 0}
    for r in train:
        if counts[r['label']] >= count // 2 or r['prompt_key'] in prompts or images.intersection(r['images']):
            continue
        selected.append(r)
        prompts.add(r['prompt_key'])
        images.update(r['images'])
        counts[r['label']] += 1
        if len(selected) == count:
            break
    assert len(selected) == count
    selected.sort(key=lambda r: r['pair_id'])
    write(a.out / 'membership.json', selected)
    protocol = dict(manifest=hashlib.sha256(manifest.read_bytes()).hexdigest(), pairs=count,
        source_split='train only', balanced_labels=counts, seed=32924,
        initialization='same fresh head; original base encoder; zero-initialized LoRA B',
        checkpoint_step326_used=False, head_config=CONFIG, head_lr=8e-5, lora_lr=1e-5,
        dropout='disabled in both arms for memorization diagnostic', weight_decay=0,
        effective_batch=count, microbatch=1, clip_grad_norm=1,
        max_steps=1 if a.smoke else 60, target='100% accuracy and BCE <= 0.10 on two successive checks',
        evaluation='same fixed training pairs, eval mode, after update; not generalization',
        comparison='compare curves at matched updates; bounded wall time may truncate either arm',
        frozen_cache='valid only for frozen original encoder; LoRA arm recomputes from raw inputs',
        deadline=a.deadline)
    write(a.out / 'protocol.json', protocol)
    model = AutoModel.from_pretrained(a.root / 'model', local_files_only=True).eval().requires_grad_(False).bfloat16()
    install(model)
    processor = AutoProcessor.from_pretrained(a.root / 'model', local_files_only=True, use_fast=False)
    adapters = [v for k, v in model.named_parameters() if '.lora_' in k]
    initial_adapters = {k: v.clone() for k, v in adapter_state(model).items()}
    inputs = []
    for r in selected:
        txt = processor(text=[r['prompt']] * 2, padding='max_length', truncation=True,
                        max_length=64, return_attention_mask=True, return_tensors='pt')
        px = processor(images=[image(data, k) for k in r['images']], return_tensors='pt')['pixel_values'].bfloat16()
        inputs.append((px, txt['input_ids'], txt['attention_mask'].bool()))
    stopped = False
    def stop(*_):
        nonlocal stopped
        stopped = True
    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)

    def encode(inp):
        px, ids, mask = inp
        with torch.autocast('cpu', dtype=torch.bfloat16):
            v = model.vision_model(pixel_values=px)
            t = model.text_model(input_ids=ids)
            native = model.logit_scale.exp().float() * (F.normalize(v.pooler_output.float(), dim=-1) * F.normalize(t.pooler_output.float(), dim=-1)).sum(-1)
        return t.last_hidden_state, mask, v.last_hidden_state, native

    # no_grad (not inference_mode): cached tensors must support head backward.
    for v in adapters:
        v.requires_grad_(False)
    with torch.no_grad():
        cached = [tuple(v.detach() for v in encode(inp)) for inp in inputs]
    labels = torch.tensor([r['label'] for r in selected], dtype=torch.float32)
    summaries = {}
    for arm in ('frozen', 'lora'):
        if stopped or time.time() >= a.deadline - 180:
            break
        out = a.out / arm
        out.mkdir()
        model.load_state_dict(initial_adapters, strict=False)
        for v in adapters:
            v.requires_grad_(arm == 'lora')
        torch.manual_seed(32925)
        head = LargeAttentionReward().eval()
        # eval mode deliberately disables dropout while retaining autograd.
        model.eval()
        groups = [dict(params=list(head.parameters()), lr=8e-5, weight_decay=0)]
        if arm == 'lora':
            groups.append(dict(params=adapters, lr=1e-5, weight_decay=0))
        optimizer = torch.optim.AdamW(groups)
        params = list(head.parameters()) + (adapters if arm == 'lora' else [])
        def logits(i):
            features = cached[i] if arm == 'frozen' else encode(inputs[i])
            with torch.autocast('cpu', dtype=torch.bfloat16):
                scores = head(*features)
            return (scores[0] - scores[1]).reshape(1)
        @torch.no_grad()
        def evaluate(step):
            z = torch.cat([logits(i) for i in range(count)])
            assert torch.isfinite(z).all()
            metric = dict(step=step, loss=float(F.binary_cross_entropy_with_logits(z, labels)),
                accuracy=float(torch.where(z == 0, .5, ((z > 0) == labels).float()).mean()),
                logits=z.tolist(), utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()))
            with (out / 'curve.jsonl').open('a') as f:
                f.write(json.dumps(metric) + '\n')
            write(out / 'progress.json', metric)
            print('OVERFIT_EVAL', arm, json.dumps(metric), flush=True)
            return metric
        def checkpoint(step):
            save(out / 'last.pt', dict(head=head.state_dict(), adapters=adapter_state(model),
                optimizer=optimizer.state_dict(), step=step, rng=torch.get_rng_state(), protocol=protocol))
        metric = evaluate(0)
        initial = dict(metric)
        if arm == 'lora':
            assert max(abs(x-y) for x,y in zip(initial['logits'], summaries['frozen']['initial']['logits'])) < 1e-5, 'Unmatched arm initialization'
        started = time.monotonic()
        # Reserve most time for the more expensive LoRA arm, and a final save.
        arm_deadline = min(a.deadline - 180, time.time() + (2700 if arm == 'frozen' else 14400))
        successes, step, step_seconds = 0, 0, 0.
        status = 'max_steps'
        for step in range(1, protocol['max_steps'] + 1):
            if stopped or time.time() + max(60, step_seconds * 1.5) >= arm_deadline:
                step -= 1
                status = 'time_limit'
                break
            tick = time.monotonic()
            optimizer.zero_grad(set_to_none=True)
            loss_sum = 0.
            for i in range(count):
                z = logits(i)
                loss = F.binary_cross_entropy_with_logits(z, labels[i:i+1])
                (loss / count).backward()
                loss_sum += float(loss.detach())
            grad = float(torch.nn.utils.clip_grad_norm_(params, 1., error_if_nonfinite=True))
            if step == 1:
                audit = dict(head_nonzero_gradient=any(v.grad is not None and bool(v.grad.count_nonzero()) for v in head.parameters()),
                    base_has_gradient=any(v.grad is not None for k,v in model.named_parameters() if '.lora_' not in k),
                    text_adapter_gradient=any(v.grad is not None and bool(v.grad.count_nonzero()) for k,v in model.named_parameters() if '.lora_' in k and k.startswith('text_model')),
                    image_adapter_gradient=any(v.grad is not None and bool(v.grad.count_nonzero()) for k,v in model.named_parameters() if '.lora_' in k and k.startswith('vision_model')))
                write(out / 'gradient-audit.json', audit)
                assert audit['head_nonzero_gradient'] and not audit['base_has_gradient']
                assert audit['text_adapter_gradient'] == (arm == 'lora')
                assert audit['image_adapter_gradient'] == (arm == 'lora')
            optimizer.step()
            step_seconds = time.monotonic() - tick
            entry = dict(step=step, loss_pre_update=loss_sum/count, gradient_norm=grad, seconds=step_seconds)
            with (out / 'steps.jsonl').open('a') as f:
                f.write(json.dumps(entry) + '\n')
            print('OVERFIT_STEP', arm, json.dumps(entry), flush=True)
            if step % 5 == 0 or step == 1 or a.smoke:
                metric = evaluate(step)
                checkpoint(step)
                successes = successes + 1 if metric['accuracy'] == 1. and metric['loss'] <= .1 else 0
                if successes >= 2:
                    status = 'passed'
                    break
        if metric['step'] != step and not stopped and time.time() < a.deadline - 120:
            metric = evaluate(step)
        checkpoint(step)
        summaries[arm] = dict(status=status, steps=step, initial=initial, final=metric,
            seconds=time.monotonic()-started, checkpoint=str(out/'last.pt'))
        write(out / 'report.json', summaries[arm])
        write(a.out / 'report.json', dict(arms=summaries, complete=len(summaries)==2, generalization_measured=False))
        del optimizer, head, params, groups
        if step:
            del loss, z
        gc.collect()
    print('OVERFIT_FINISHED', json.dumps(summaries), flush=True)
    if a.smoke:
        assert len(summaries) == 2 and all(v['steps'] == 1 for v in summaries.values())


if __name__ == '__main__':
    main()
