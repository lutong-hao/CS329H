"""Inference/training contract for adapters trained only on the final K steps.

Uses the existing StudentSampler; apply the frozen base during the prefix, then
enable the adapter for the suffix. Passing an always-on adapter to a stock
pipeline would evaluate a different model. No extra denoising steps are added.
"""
def sample_gated(student,noise,conditioning,active_steps=2,*,checkpointing=False):
    if not 1<=active_steps<=len(student.scheduler.timesteps):
        raise ValueError('active_steps must select a nonempty denoising suffix')
    flags=[(p,p.requires_grad) for p in student.pipe.unet.parameters()]
    try:
        with student.original():
            prefix=student.freeze_prefix(noise,conditioning,active_steps)
    finally:
        # PEFT's adapter enable/disable can also toggle requires_grad. Preserve
        # the caller's inference/training state when leaving the base prefix.
        for p,flag in flags:p.requires_grad_(flag)
    return student.sample(noise,conditioning,active_steps,
                          checkpointing=checkpointing,prefix=prefix)
