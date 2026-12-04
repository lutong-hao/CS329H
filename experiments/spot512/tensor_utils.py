"""Small helpers copied from the executed diagnostic and DPO seed utilities."""
import hashlib

import torch


def flat(grads, params):
    return torch.cat([
        (g.detach() if g is not None else torch.zeros_like(p)).reshape(-1).cpu()
        for g, p in zip(grads, params)
    ])


def stable_seed(*parts):
    digest = hashlib.sha256(':'.join(map(str, parts)).encode()).digest()
    return int.from_bytes(digest[:8], 'little') % (2**63 - 1)


def validate_cache_config(cfg):
    """This published experiment supports the measured 512px/10-step model."""
    if (cfg.student_resolution, cfg.student_steps, cfg.precision) != (512, 10, 'fp32'):
        raise ValueError('Expected a 512x512, 10-step, fp32 original-student cache')
