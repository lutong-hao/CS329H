"""Per-prompt gradient clipping for accumulated LoRA updates.

The probe found the feature -> LoRA gradient amplification varies 10x-3,900x across
prompts and seeds, so one prompt can dominate the global clip and AdamW's second
moment. Clipping each prompt's contribution before summing bounds that influence.
"""
import math

import torch


def snapshot(params):
    return [None if p.grad is None else p.grad.detach().clone() for p in params]


def clip_contribution(params, before, max_norm, loss_scale=1.0):
    """Clip the gradient added since `before` to `max_norm` (in unscaled units).

    Gradients may carry an AMP loss scale; `loss_scale` converts them. Non-finite
    contributions are left untouched so the AMP retry logic still sees the overflow.
    Returns the contribution's unscaled norm before clipping.
    """
    deltas = []
    for p, b in zip(params, before):
        if p.grad is None:
            deltas.append(None)
        else:
            deltas.append(p.grad.detach() if b is None else p.grad.detach() - b)
    squared = sum(float(d.float().square().sum()) for d in deltas if d is not None)
    norm = math.sqrt(squared) / loss_scale if math.isfinite(squared) else float("inf")
    if max_norm > 0 and math.isfinite(norm) and norm > max_norm:
        factor = max_norm / norm
        with torch.no_grad():
            for p, b, d in zip(params, before, deltas):
                if d is not None:
                    p.grad.copy_((0 if b is None else b) + d * factor)
    return norm
