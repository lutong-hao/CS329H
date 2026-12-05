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
    """Same pooled coordinates as preference.pretrained_geometry.PickScore.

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

    def encode_images(self, images):
        pixels = self.preprocess(images)

        def encode(x):
            return self.model.vision_model(pixel_values=x).pooler_output

        if self.use_checkpoint and torch.is_grad_enabled() and pixels.requires_grad:
            return checkpoint(encode, pixels, use_reentrant=False)
        return encode(pixels)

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
    def __init__(self, cfg, trainable=False):
        self.cfg = cfg
        self.dtype = dtype_for(cfg)
        self.pipe = StableDiffusionPipeline.from_pretrained(
            cfg.student_model, revision=cfg.student_revision, torch_dtype=self.dtype,
            variant=cfg.student_variant, use_safetensors=True,
        ).to("cuda")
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
        self.scheduler.set_timesteps(cfg.student_steps, device="cuda")

    def parameters(self):
        return [p for p in self.pipe.unet.parameters() if p.requires_grad]

    @contextmanager
    def original(self):
        # A frozen base + disabled LoRA is exactly the original student. This
        # avoids a second resident UNet. Never disable during an active replay.
        if self.has_adapter:
            self.pipe.unet.disable_adapters()
        try:
            yield
        finally:
            if self.has_adapter:
                self.pipe.unet.enable_adapters()

    @torch.no_grad()
    def conditioning(self, prompt):
        positive, negative = self.pipe.encode_prompt(
            prompt=prompt, device=torch.device("cuda"), num_images_per_prompt=1,
            do_classifier_free_guidance=True, negative_prompt="",
        )
        return torch.cat([negative, positive]).to(self.dtype)

    def noise(self, seed):
        # CPU generator gives repeatable initial noise across reference/replay.
        generator = torch.Generator(device="cpu").manual_seed(seed)
        shape = (1, self.pipe.unet.config.in_channels,
                 self.cfg.student_resolution // self.pipe.vae_scale_factor,
                 self.cfg.student_resolution // self.pipe.vae_scale_factor)
        return torch.randn(shape, generator=generator, dtype=torch.float32).to("cuda", self.dtype)

    def sample(self, noise, conditioning, gradient_steps=0):
        if not 0 <= gradient_steps <= len(self.scheduler.timesteps):
            raise ValueError("Invalid gradient_steps")
        latents = noise.detach().clone() * self.scheduler.init_noise_sigma
        cutoff = len(self.scheduler.timesteps) - gradient_steps

        for i, t in enumerate(self.scheduler.timesteps):
            track = gradient_steps > 0 and i >= cutoff
            if i == cutoff:
                latents = latents.detach()  # Truncated BPTT boundary.

            # Bind t now: checkpoint recomputes later, after the loop ends.
            def predict(x, timestep=t):
                inp = self.scheduler.scale_model_input(torch.cat([x, x]), timestep)
                amp = torch.autocast("cuda", dtype=self.dtype) if self.dtype != torch.float32 else nullcontext()
                with amp:
                    eps = self.pipe.unet(inp, timestep, encoder_hidden_states=conditioning,
                                         return_dict=False)[0]
                uncond, cond = eps.chunk(2)
                return uncond + self.cfg.student_guidance * (cond - uncond)

            with torch.enable_grad() if track else torch.no_grad():
                if track and self.cfg.activation_checkpointing:
                    eps = checkpoint(predict, latents, use_reentrant=False)
                else:
                    eps = predict(latents)
                # eta=0: no added noise and no mutable multistep solver history.
                latents = self.scheduler.step(eps, t, latents, eta=0.0, return_dict=False)[0]

        def decode(z):
            decoded = self.pipe.vae.decode(z.float() / self.pipe.vae.config.scaling_factor,
                                           return_dict=False)[0]
            return (decoded / 2 + 0.5).clamp(0, 1)

        with torch.enable_grad() if gradient_steps else torch.no_grad():
            if gradient_steps and self.cfg.activation_checkpointing:
                return checkpoint(decode, latents, use_reentrant=False)
            return decode(latents)
