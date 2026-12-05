"""Diffusion-DPO for the vector diffusion model.

Objective: Wallace et al., arXiv:2311.12908, Eq. 14. Uses the released
implementation's mean epsilon MSE and -0.5 * beta_dpo convention:
https://github.com/SalesforceAIResearch/DiffusionDPO/blob/main/train.py
Velocity predictions are converted to epsilon before computing errors.
No reward network, teacher, oracle geometry, or preservation projector is used.
"""
from __future__ import annotations

import copy
import json
import time

import torch
from torch.nn import functional as F

from .models import freeze, schedule
from .run import checkpoint, fingerprint, load_state, save_json


def epsilon_error(model, x, c, t, noise):
    alpha, sigma = schedule(t)
    noisy = alpha[:, None] * x + sigma[:, None] * noise
    velocity = model(noisy, c, t)
    epsilon = sigma[:, None] * noisy + alpha[:, None] * velocity
    return (epsilon - noise).square().mean(-1)


def preference_logits(model, reference, c, a, b, t, noise, beta_dpo):
    # Both pair members and both models see the identical timestep and noise.
    x = torch.cat([a, b])
    cc, tt, nn = torch.cat([c, c]), torch.cat([t, t]), torch.cat([noise, noise])
    errors = epsilon_error(model, x, cc, tt, nn)
    with torch.no_grad():
        ref_errors = epsilon_error(reference, x, cc, tt, nn)
    improvement_a, improvement_b = (errors - ref_errors).chunk(2)
    return -0.5 * beta_dpo * (improvement_a - improvement_b), errors, ref_errors


def draw_corruption(count, dim, generator, timesteps=1000):
    # Midpoint discretization of the existing continuous cosine schedule.
    t = (torch.randint(timesteps, (count,), generator=generator).float() + .5) / timesteps
    return t, torch.randn(count, dim, generator=generator)


@torch.no_grad()
def validation_stats(model, reference, data, beta_dpo, seed, draws=4, batch=256):
    c, a, b, y = data[:4]
    generator = torch.Generator().manual_seed(seed)
    logits_sum = torch.zeros_like(y)
    nll_sum = 0.
    for _ in range(draws):
        for start in range(0, len(y), batch):
            stop = min(start + batch, len(y))
            t, noise = draw_corruption(stop-start, a.shape[-1], generator)
            logits, _, _ = preference_logits(model, reference, c[start:stop], a[start:stop],
                                             b[start:stop], t, noise, beta_dpo)
            nll_sum += F.binary_cross_entropy_with_logits(logits, y[start:stop], reduction='sum').item()
            logits_sum[start:stop] += logits
    average_logits = logits_sum / draws
    return {'expected_noisy_nll': nll_sum / (len(y)*draws),
            'averaged_logit_nll': F.binary_cross_entropy_with_logits(average_logits, y).item(),
            'averaged_logit_accuracy': ((average_logits > 0) == (y > .5)).float().mean().item(),
            'pairs': len(y), 'corruptions_per_pair': draws}


def train(reference, data, validation, recipe, seed, directory, log):
    """Return fixed endpoints, recording validation without using test outcomes."""
    directory.mkdir(parents=True, exist_ok=True)
    record = directory / 'training.json'
    if record.exists():
        return json.loads(record.read_text())
    started = time.monotonic()
    reference_hash = fingerprint(reference)
    model = copy.deepcopy(reference)
    model.train().requires_grad_(True)
    optimizer = torch.optim.Adam(model.parameters(), lr=recipe['lr'])
    generator = torch.Generator().manual_seed(seed + 1801)
    endpoints, trace = [], []
    c_all, a_all, b_all, y_all = data[:4]
    for step in range(1, max(recipe['steps']) + 1):
        ids = torch.randint(len(y_all), (recipe['batch_pairs'],), generator=generator)
        c, a, b, y = [x[ids] for x in (c_all, a_all, b_all, y_all)]
        t, noise = draw_corruption(len(ids), a.shape[-1], generator, recipe['timesteps'])
        logits, err, ref_err = preference_logits(model, reference, c, a, b, t, noise, recipe['beta_dpo'])
        # Equivalent to ordering each observed winner first and applying -log sigmoid.
        loss = F.binary_cross_entropy_with_logits(logits, y)
        if not torch.isfinite(loss):
            raise FloatingPointError('Non-finite Diffusion-DPO loss')
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 5.)
        optimizer.step()
        if step % 200 == 0 or step in recipe['steps']:
            trace.append({'step': step, 'loss': loss.item(), 'gradient_norm': float(norm),
                          'epsilon_mse': err.mean().item(), 'reference_epsilon_mse': ref_err.mean().item()})
        if step in recipe['steps']:
            train_seconds = time.monotonic()-started
            val = validation_stats(model, reference, validation, recipe['beta_dpo'], seed+1802,
                                   draws=recipe['validation_draws'])
            path = directory / f'step{step}.pt'
            checkpoint(path, model.state_dict())
            endpoints.append({'step': step, 'checkpoint': str(path), 'validation': val,
                              'wall_seconds': train_seconds, 'model_hash': fingerprint(model)})
            log('dpo_endpoint', recipe=directory.name, step=step,
                validation_nll=val['expected_noisy_nll'], seconds=train_seconds)
    assert fingerprint(reference) == reference_hash, 'DPO reference model changed'
    result = {'recipe': recipe, 'endpoints': endpoints, 'trace': trace,
              'reference_hash': reference_hash, 'wall_seconds': time.monotonic()-started}
    save_json(record, result)
    return result
