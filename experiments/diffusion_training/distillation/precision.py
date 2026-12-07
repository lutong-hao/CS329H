"""Apply one real optimizer update, retrying recoverable AMP overflows."""
import math

import torch


def scaled_optimizer_update(backward, params, optimizer, scaler, rng, max_grad_norm,
                            *, max_retries=10, on_retry=None):
    """Run a complete effective batch again at a lower loss scale if needed.

    ``backward`` owns the forward pass and all scaled backward calls, returning
    diagnostics for that attempt. Failed attempts never advance the optimizer.
    Restore sampling RNGs before replay so changing the scale does not select a
    different batch. The return value describes exactly one optimizer update.
    """
    if not isinstance(max_retries, int) or isinstance(max_retries, bool) or max_retries < 0:
        raise ValueError("max_retries must be a nonnegative integer")
    if not math.isfinite(max_grad_norm) or max_grad_norm <= 0:
        raise ValueError("max_grad_norm must be positive and finite")
    params = list(params)
    sampling_state = rng.get_state()
    cpu_state = torch.get_rng_state()
    cuda_states = torch.cuda.get_rng_state_all() if any(p.is_cuda for p in params) else None

    def restore_rngs():
        rng.set_state(sampling_state)
        torch.set_rng_state(cpu_state)
        if cuda_states is not None:
            torch.cuda.set_rng_state_all(cuda_states)

    for attempt in range(1, max_retries + 2):
        if attempt > 1:
            restore_rngs()
        optimizer.zero_grad(set_to_none=True)
        result = backward()
        if not any(p.grad is not None for p in params):
            raise RuntimeError("No LoRA gradients; differentiable sampling path is broken")
        scaler.unscale_(optimizer)
        grads = [p.grad for p in params if p.grad is not None]
        finite_by_device = {}
        for grad in grads:
            finite_by_device.setdefault(grad.device, []).append(torch.isfinite(grad).all())
        # Transfer one count per device, rather than synchronizing for every
        # LoRA gradient tensor on each successful update.
        nonfinite_tensors = sum(int((~torch.stack(flags)).sum().item())
                                for flags in finite_by_device.values())
        if nonfinite_tensors:
            if not scaler.is_enabled():
                optimizer.zero_grad(set_to_none=True)
                raise FloatingPointError("Non-finite gradients with AMP loss scaling disabled")
            scale_before = float(scaler.get_scale())
            if not math.isfinite(scale_before) or scale_before <= 0:
                optimizer.zero_grad(set_to_none=True)
                raise FloatingPointError(f"Invalid AMP loss scale before backoff: {scale_before}")

            # unscale_ normally records the overflow and step skips AdamW.
            # Guard the exceptional case where unscaling itself produced a
            # non-finite value not recorded by the scaler's pre-unscale check.
            def reject_optimizer_step(_optimizer, _args, _kwargs):
                raise FloatingPointError(
                    "GradScaler attempted an optimizer step with non-finite gradients"
                )

            guard = optimizer.register_step_pre_hook(reject_optimizer_step)
            try:
                scaler.step(optimizer)
            finally:
                guard.remove()
                optimizer.zero_grad(set_to_none=True)
            scaler.update()
            scale_after = float(scaler.get_scale())
            if not math.isfinite(scale_after) or not 0 < scale_after < scale_before:
                raise FloatingPointError(
                    f"AMP loss scale did not decrease safely: {scale_before} -> {scale_after}"
                )
            will_retry = attempt <= max_retries
            event = dict(attempt=attempt, scale_before=scale_before, scale_after=scale_after,
                         nonfinite_tensors=nonfinite_tensors, will_retry=will_retry)
            if on_retry is not None:
                on_retry(event, result)
            if not will_retry:
                restore_rngs()
                raise FloatingPointError(
                    f"Non-finite gradients persisted after {max_retries} AMP retries "
                    f"({attempt} attempts); last loss scale {scale_before} -> {scale_after}"
                )
            continue

        # Finite elements can still overflow a float32 norm reduction. This is
        # not a scaler-detected overflow; never permit an update in that case.
        try:
            grad_norm = torch.nn.utils.clip_grad_norm_(params, max_grad_norm, error_if_nonfinite=True)
        except RuntimeError as exc:
            if "non-finite" in str(exc):
                optimizer.zero_grad(set_to_none=True)
                raise FloatingPointError(
                    "Gradient norm is non-finite despite finite gradient elements; "
                    "AMP backoff cannot classify this as a recorded gradient overflow"
                ) from exc
            raise
        scaler.step(optimizer)
        scaler.update()
        return result, grad_norm
