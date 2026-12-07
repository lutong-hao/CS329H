"""Frozen CLIP encoders (TODO 0.3).

Features are stored UN-normalized in float16. Normalize later where needed
(``f / f.norm(dim=-1, keepdim=True)``), so we keep both options open.
"""

from __future__ import annotations

import io
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
from PIL import Image


class ClipEncoder:
    """Frozen open_clip model for batched, gradient-free image and text encoding."""
    def __init__(self, model_name: str, pretrained: str, device: torch.device, batch_size: int = 128):
        """Load the model, its preprocessing transform and tokenizer, in eval mode on ``device``."""
        import open_clip

        self.model, _, self.preprocess = open_clip.create_model_and_transforms(model_name, pretrained=pretrained)
        self.tokenizer = open_clip.get_tokenizer(model_name)
        self.model = self.model.to(device).eval().requires_grad_(False)
        self.device = device
        self.batch_size = batch_size
        # fp16 autocast on CUDA (fast); fp32 elsewhere (MPS/CPU fp16 is flaky)
        self._autocast = device.type == "cuda"

    @classmethod
    def from_config(cls, cfg: dict, device: torch.device, batch_size: int = 128) -> "ClipEncoder":
        """Build from the ``clip.model`` / ``clip.pretrained`` entries of the shared config."""
        return cls(cfg["clip"]["model"], cfg["clip"]["pretrained"], device, batch_size)

    def _run(self, fn, x: torch.Tensor) -> np.ndarray:
        """Apply one encoder function to a batch; returns [n, d] float16 numpy features."""
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16, enabled=self._autocast):
            return fn(x.to(self.device, non_blocking=True)).float().cpu().numpy().astype(np.float16)

    def _load(self, b: bytes) -> torch.Tensor:
        """Decode JPEG bytes and apply CLIP preprocessing; returns a [3, H, W] tensor."""
        with Image.open(io.BytesIO(b)) as im:
            return self.preprocess(im.convert("RGB"))

    def encode_jpegs(self, jpegs: list[bytes], pool: ThreadPoolExecutor | None = None) -> np.ndarray:
        """JPEG bytes -> [n, d] float16 image features."""
        out = []
        for i in range(0, len(jpegs), self.batch_size):
            chunk = jpegs[i: i + self.batch_size]
            tensors = list(pool.map(self._load, chunk)) if pool else [self._load(b) for b in chunk]
            out.append(self._run(self.model.encode_image, torch.stack(tensors)))
        return np.concatenate(out) if out else np.zeros((0, self.dim), np.float16)

    def encode_texts(self, texts: list[str]) -> np.ndarray:
        """Prompts -> [n, d] float16 text features (truncated to CLIP's 77 tokens)."""
        out = []
        # text encoding is much cheaper than image encoding, so use 4x larger batches
        for i in range(0, len(texts), self.batch_size * 4):
            out.append(self._run(self.model.encode_text, self.tokenizer(texts[i: i + self.batch_size * 4])))
        return np.concatenate(out) if out else np.zeros((0, self.dim), np.float16)

    @property
    def dim(self) -> int:
        """Embedding dimension d (shared by image and text features)."""
        return int(self.model.visual.output_dim)
