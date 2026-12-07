"""Frozen PickScore features and an explicitly differentiable SD1.5 sampler."""
from contextlib import contextmanager, nullcontext

import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from transformers import CLIPModel, CLIPProcessor
from diffusers import DDIMScheduler, StableDiffusionPipeline
from peft import LoraConfig


def dtype_for(cfg):
    return {"fp16": torch.float16, "bf16": torch.bfloat16, "fp32": torch.float32}[cfg.precision]


def require_cuda(cfg):
    if not torch.cuda.is_available():
        raise RuntimeError("Run this image-distillation pipeline on a CUDA GPU")
    if cfg.precision == "bf16" and not torch.cuda.is_bf16_supported():
        raise RuntimeError("This GPU does not support bf16; use fp16")


class PickScoreFeatures:
    """Frozen PickScore pooled image coordinates.

    f(x) is the post-layernorm CLS feature BEFORE visual_projection and L2
    normalization. The head is r(f,c) = exp(logit_scale) <normalize(W f), t(c)>.
    Parameters stay frozen, but image -> feature derivatives remain available.
    """

    def __init__(self, cfg, device="cuda"):
        self.device = torch.device(device)
        self.model = CLIPModel.from_pretrained(
            cfg.pickscore_model, revision=cfg.pickscore_revision,
            torch_dtype=torch.float32, attn_implementation="eager",
        ).to(device).eval().requires_grad_(False)
        self.processor = CLIPProcessor.from_pretrained(
            cfg.pickscore_processor, revision=cfg.processor_revision, use_fast=False,
        )
        self.use_checkpoint = cfg.activation_checkpointing
        ip = self.processor.image_processor
        self.resize = ip.size["shortest_edge"]
        self.crop = (ip.crop_size["height"], ip.crop_size["width"])
        self.mean = torch.tensor(ip.image_mean, device=device)[None, :, None, None]
        self.std = torch.tensor(ip.image_std, device=device)[None, :, None, None]

    def preprocess(self, images):
        # Tensor input is RGB float in [0,1]. No PIL/NumPy conversion, rescaling
        # by 255, or detach: all three would alter or break the training path.
        h, w = images.shape[-2:]
        size = (self.resize, int(self.resize * w / h)) if h <= w else (int(self.resize * h / w), self.resize)
        x = F.interpolate(images.float(), size=size, mode="bicubic", align_corners=False, antialias=True)
        ch, cw = self.crop
        top, left = (size[0] - ch) // 2, (size[1] - cw) // 2
        return (x[:, :, top:top + ch, left:left + cw] - self.mean) / self.std

    def encode_images(self, images, *, checkpointing=None, trace=None):
        if trace is not None:
            trace.record("pickscore/images", images)
        pixels = self.preprocess(images)
        if trace is not None:
            trace.record("pickscore/pixels", pixels)

        def encode(x):
            return self.model.vision_model(pixel_values=x).pooler_output

        use_checkpoint = self.use_checkpoint if checkpointing is None else checkpointing
        if use_checkpoint and torch.is_grad_enabled() and pixels.requires_grad:
            features = checkpoint(encode, pixels, use_reentrant=False)
        else:
            features = encode(pixels)
        if trace is not None:
            trace.record("pickscore/features", features)
        return features

    @torch.no_grad()
    def encode_text(self, prompts):
        text = self.processor(text=prompts, padding=True, truncation=True,
                              max_length=77, return_tensors="pt").to(self.device)
        return F.normalize(self.model.get_text_features(**text), dim=-1)

    def score(self, features, text_features):
        projected = F.normalize(self.model.visual_projection(features), dim=-1)
        return self.model.logit_scale.exp() * (projected * text_features).sum(-1)

    def gradients(self, features, text_features):
        with torch.enable_grad():
            f = features.detach().float().requires_grad_(True)
            # No batch-coupled operations: differentiating the score sum yields
            # one scalar-reward gradient per example, not a preference-loss grad.
            g = torch.autograd.grad(self.score(f, text_features).sum(), f)[0]
        return g.detach()


class StudentSampler:
    def __init__(self, cfg, trainable=False, *, device="cuda"):
        self.cfg = cfg
        self.dtype = dtype_for(cfg)
        self.device = torch.device(device)
        self.pipe = StableDiffusionPipeline.from_pretrained(
            cfg.student_model, revision=cfg.student_revision, torch_dtype=self.dtype,
            variant=cfg.student_variant, use_safetensors=True,
        ).to(self.device)
        self.pipe.set_progress_bar_config(disable=True)
        self.pipe.scheduler = DDIMScheduler.from_config(self.pipe.scheduler.config)
        self.pipe.unet.eval().requires_grad_(False)
        self.pipe.text_encoder.eval().requires_grad_(False)
        # Decode in float32 for stability; frozen weights still pass input grads.
        self.pipe.vae.to(dtype=torch.float32).eval().requires_grad_(False)
        self.has_adapter = trainable
        if trainable:
            self.pipe.unet.add_adapter(LoraConfig(
                r=cfg.lora_rank, lora_alpha=cfg.lora_rank, lora_dropout=0.0,
                init_lora_weights=True, target_modules=["to_q", "to_k", "to_v", "to_out.0"],
            ))
            # AdamW master weights and grads in fp32, frozen UNet in requested dtype.
            for p in self.pipe.unet.parameters():
                if p.requires_grad:
                    p.data = p.data.float()
        self.pipe.unet.eval()  # Deterministic replay; eval does not disable autograd.
        self.scheduler = self.pipe.scheduler
        self.scheduler.set_timesteps(cfg.student_steps, device=self.device)

    def parameters(self):
        return [p for p in self.pipe.unet.parameters() if p.requires_grad]

    def load_adapter(self, checkpoint_dir):
        """Load the exported adapter through the same local inference path."""
        self.pipe.load_lora_weights(
            str(checkpoint_dir), weight_name="pytorch_lora_weights.safetensors",
            local_files_only=True, use_safetensors=True,
        )
        self.has_adapter = True
        self.pipe.unet.eval()

    @contextmanager
    def original(self):
        # A frozen base + disabled LoRA is exactly the original student. This
        # avoids a second resident UNet. Never disable during an active replay.
        if not self.has_adapter:
            yield
            return
        unet = self.pipe.unet
        flags = [(p, p.requires_grad) for p in unet.parameters()]
        unet.disable_adapters()
        self.has_adapter = False
        try:
            yield
        finally:
            unet.enable_adapters()
            self.has_adapter = True
            for parameter, required in flags:
                if parameter.requires_grad != required:
                    parameter.requires_grad_(required)

    @torch.no_grad()
    def conditioning(self, prompt):
        positive, negative = self.pipe.encode_prompt(
            prompt=prompt, device=self.device, num_images_per_prompt=1,
            do_classifier_free_guidance=True, negative_prompt="",
        )
        return torch.cat([negative, positive]).to(self.dtype)

    def noise(self, seed):
        # CPU generator gives repeatable initial noise across reference/replay.
        generator = torch.Generator(device="cpu").manual_seed(seed)
        shape = (1, self.pipe.unet.config.in_channels,
                 self.cfg.student_resolution // self.pipe.vae_scale_factor,
                 self.cfg.student_resolution // self.pipe.vae_scale_factor)
        return torch.randn(shape, generator=generator, dtype=torch.float32).to(self.device, self.dtype)

    def _predict(self, latents, conditioning, timestep):
        inp = self.scheduler.scale_model_input(torch.cat([latents, latents]), timestep)
        amp = torch.autocast(self.device.type, dtype=self.dtype) if self.dtype != torch.float32 else nullcontext()
        with amp:
            eps = self.pipe.unet(inp, timestep, encoder_hidden_states=conditioning,
                                 return_dict=False)[0]
        uncond, cond = eps.chunk(2)
        return uncond + self.cfg.student_guidance * (cond - uncond)

    @torch.no_grad()
    def _advance(self, latents, conditioning, timesteps):
        for t in timesteps:
            eps = self._predict(latents, conditioning, t)
            latents = self.scheduler.step(eps, t, latents, eta=0.0, return_dict=False)[0]
        return latents

    def _base_step_count(self):
        active = getattr(self.cfg, "lora_active_steps", None)
        return len(self.scheduler.timesteps) - active if active is not None and self.has_adapter else 0

    @torch.no_grad()
    def freeze_prefix(self, noise, conditioning, gradient_steps):
        """Materialize the fixed detached prefix for truncated-gradient checks.

        Returned latents are at the input of the first differentiated step,
        including initial scheduler scaling. Reuse this exact tensor for both
        parameter perturbations; regenerating it tests a different derivative.
        """
        if not 1 <= gradient_steps <= len(self.scheduler.timesteps):
            raise ValueError("Invalid gradient_steps for a frozen prefix")
        latents = noise.detach().clone() * self.scheduler.init_noise_sigma
        cutoff = len(self.scheduler.timesteps) - gradient_steps
        base_end = min(cutoff, self._base_step_count())
        if base_end:
            with self.original():
                latents = self._advance(latents, conditioning, self.scheduler.timesteps[:base_end])
        latents = self._advance(latents, conditioning, self.scheduler.timesteps[base_end:cutoff])
        return latents.detach().clone()

    def sample(self, noise, conditioning, gradient_steps=0, *, checkpointing=None,
               trace=None, prefix=None):
        """Shared training/evaluation/preview sampler with optional diagnostics.

        ``trace.record(name, tensor)`` observes graph boundaries outside all
        checkpoint closures, so recomputation cannot double-count observations.
        ``prefix`` is a detached result from ``freeze_prefix`` on the same
        noise, conditioning, and gradient_steps; only its suffix is rerun.
        For gated inference a supplied prefix ends at the adapter activation boundary.
        Neither option changes the configured precision or clipping policy.
        """
        if not 0 <= gradient_steps <= len(self.scheduler.timesteps):
            raise ValueError("Invalid gradient_steps")
        latents = noise.detach().clone() * self.scheduler.init_noise_sigma
        cutoff = len(self.scheduler.timesteps) - gradient_steps
        first = 0
        if prefix is not None:
            suffix = gradient_steps or getattr(self.cfg, "lora_active_steps", None)
            if not suffix:
                raise ValueError("A frozen prefix requires gradient_steps > 0")
            if (prefix.shape != noise.shape or prefix.dtype != noise.dtype or
                    prefix.device != noise.device):
                raise ValueError("Frozen prefix must match noise shape, dtype, and device")
            latents = prefix.detach().clone()
            first = len(self.scheduler.timesteps) - suffix
        base_end = self._base_step_count()
        if first < base_end:
            with self.original():
                latents = self._advance(latents, conditioning, self.scheduler.timesteps[first:base_end])
            first = base_end
        use_checkpoint = self.cfg.activation_checkpointing if checkpointing is None else checkpointing

        for i, t in enumerate(self.scheduler.timesteps):
            if i < first:
                continue
            track = gradient_steps > 0 and i >= cutoff
            if i == cutoff:
                latents = latents.detach()  # Truncated BPTT boundary.
                if trace is not None and track:
                    # Expose the suffix-input adjoint without reconnecting the
                    # detached prefix. Parameter gradients are unchanged.
                    latents.requires_grad_(True)
            if trace is not None:
                trace.record(f"denoise/{i:02d}/input", latents)

            # Bind t now: checkpoint recomputes later, after the loop ends.
            def predict(x, timestep=t):
                return self._predict(x, conditioning, timestep)

            with torch.enable_grad() if track else torch.no_grad():
                if track and use_checkpoint:
                    eps = checkpoint(predict, latents, use_reentrant=False)
                else:
                    eps = predict(latents)
                if trace is not None:
                    trace.record(f"denoise/{i:02d}/prediction", eps)
                # eta=0: no added noise and no mutable multistep solver history.
                latents = self.scheduler.step(eps, t, latents, eta=0.0, return_dict=False)[0]
                if trace is not None:
                    trace.record(f"denoise/{i:02d}/output", latents)

        def decode(z):
            return self.pipe.vae.decode(z, return_dict=False)[0]

        with torch.enable_grad() if gradient_steps else torch.no_grad():
            vae_input = latents.float() / self.pipe.vae.config.scaling_factor
            if trace is not None:
                trace.record("vae/input", vae_input)
            if gradient_steps and use_checkpoint:
                decoded = checkpoint(decode, vae_input, use_reentrant=False)
            else:
                decoded = decode(vae_input)
            image = (decoded / 2 + 0.5).clamp(0, 1)
            if trace is not None:
                trace.record("vae/output", decoded)
                trace.record("image/output", image)
            return image
