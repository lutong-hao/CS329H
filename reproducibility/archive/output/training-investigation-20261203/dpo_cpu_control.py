"""Production-hyperparameter DPO wiring control; random tiny UNet, NOT SD1.5.

Uses the reviewed production loss/reference implementation and actual rank,
beta, learning rate, precision and clip norm. Fixed corruptions test whether
the optimizer can fit an example, not image quality or real-model convergence.
"""
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
import json
import sys
import time

import torch
from diffusers import UNet2DConditionModel
from peft import LoraConfig

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1] / 'review-training-20261203-v2'
sys.path.insert(0, str(REPO))
from distillation import dpo


class Student:
    dtype = torch.float32

    def __init__(self, unet):
        self.pipe = SimpleNamespace(unet=unet)

    @contextmanager
    def original(self):
        self.pipe.unet.disable_adapters()
        try:
            yield
        finally:
            self.pipe.unet.enable_adapters()


def run(seed, beta, lr, steps=250):
    torch.manual_seed(seed)
    unet = UNet2DConditionModel(sample_size=8, in_channels=4, out_channels=4,
        layers_per_block=1, block_out_channels=(16, 32),
        down_block_types=('CrossAttnDownBlock2D', 'DownBlock2D'),
        up_block_types=('UpBlock2D', 'CrossAttnUpBlock2D'),
        cross_attention_dim=8, attention_head_dim=4, norm_num_groups=4)
    unet.eval().requires_grad_(False)
    unet.add_adapter(LoraConfig(r=8, lora_alpha=8, lora_dropout=0.0,
        target_modules=['to_q', 'to_k', 'to_v', 'to_out.0']))
    student = Student(unet)
    params = [p for p in unet.parameters() if p.requires_grad]
    frozen = {n: p.detach().clone() for n, p in unet.named_parameters() if not p.requires_grad}
    start = [p.detach().clone() for p in params]
    noisy = torch.randn(2, 4, 8, 8)
    target = torch.randn(1, 4, 8, 8).repeat(2, 1, 1, 1)
    timestep = torch.tensor([200, 200])
    condition = torch.randn(1, 6, 8).repeat(2, 1, 1)
    optimizer = torch.optim.AdamW(params, lr=lr, weight_decay=0)
    with torch.no_grad():
        baseline = unet(noisy, timestep, encoder_hidden_states=condition).sample
    records = []
    reference_start = None
    started = time.monotonic()
    for step in range(steps + 1):
        optimizer.zero_grad(set_to_none=True)
        current, reference = dpo.denoising_errors(student, noisy, timestep,
            condition, target, checkpointing=True)
        if reference_start is None:
            reference_start = reference.detach().clone()
        assert torch.equal(reference, reference_start), 'Reference drifted'
        loss, logits = dpo.diffusion_dpo_loss(current, reference, beta)
        if step in (0, 1, 10, 25, 50, 100, 250):
            with torch.no_grad():
                pred = unet(noisy, timestep, encoder_hidden_states=condition).sample
            records.append(dict(step=step, loss=float(loss.detach()), logit=float(logits.detach()),
                margin_improvement=float(-((current-reference)[0, 0] - (current-reference)[0, 1]).detach()),
                prediction_relative_change=float((pred-baseline).norm()/baseline.norm()),
                adapter_displacement=float(torch.cat([(p-s).flatten() for p, s in zip(params,start)]).norm())))
        if step == steps:
            break
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
        optimizer.step()
        if step == 0:
            first_gradient_norm = float(norm)
    assert all(torch.equal(dict(unet.named_parameters())[n], p) for n,p in frozen.items())
    assert records[0]['logit'] == 0
    assert records[-1]['loss'] < records[0]['loss']
    return dict(seed=seed, beta=beta, learning_rate=lr, steps=steps,
        first_gradient_norm=first_gradient_norm, reference_unchanged=True,
        frozen_parameters_unchanged=True, records=records,
        seconds=time.monotonic()-started)


if __name__ == '__main__':
    torch.set_num_threads(2)
    results = dict(scope='CPU random tiny diffusers UNet, fixed pair/corruption; wiring/scale control only. No claim of SD1.5 quality or real-data learning rate.',
        source_commit='29aee47531d690da3282b6b059d69261be09bd94', torch=torch.__version__, runs=[])
    for seed in (329, 330, 331):
        for beta, lr in ((5000, 1e-5), (500, 1e-5), (5000, 1e-4)):
            item = run(seed, beta, lr)
            results['runs'].append(item)
            (HERE/'dpo-cpu-control.json').write_text(json.dumps(results, indent=2)+'\n')
            print(json.dumps(dict(seed=seed,beta=beta,lr=lr,final=item['records'][-1],seconds=item['seconds'])), flush=True)
