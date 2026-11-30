from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path


@dataclass
class Config:
    prompts: str = "distillation/prompts.txt"
    output: str = "output/distillation/pickscore"
    teacher_model: str = "stabilityai/stable-diffusion-xl-base-1.0"
    student_model: str = "stable-diffusion-v1-5/stable-diffusion-v1-5"
    pickscore_model: str = "yuvalkirstain/PickScore_v1"
    pickscore_processor: str = "laion/CLIP-ViT-H-14-laion2B-s32B-b79K"
    teacher_revision: str = "main"
    student_revision: str = "main"
    pickscore_revision: str = "main"
    processor_revision: str = "main"
    teacher_variant: str | None = None
    student_variant: str | None = None
    precision: str = "fp16"
    seed: int = 329
    teacher_resolution: int = 1024
    student_resolution: int = 512
    teacher_steps: int = 30
    student_steps: int = 30
    gradient_steps: int = 8
    teacher_guidance: float = 5.0
    student_guidance: float = 7.5
    teacher_samples: int = 8
    anchors_per_source: int = 4
    student_anchors_per_prompt: int | None = None
    rank: int = 64
    teacher_source: str = "generated"
    comparison_manifest_sha256: str = ""
    comparison_gradient: str = "scalar_score"
    student_batch: int = 4
    teacher_batch: int = 8
    epsilon: float = 0.05
    preservation_weight: float = 0.0
    learning_rate: float = 1e-5
    updates: int = 1000
    accumulation_steps: int = 1
    lora_rank: int = 8
    max_grad_norm: float = 1.0
    checkpoint_every: int = 100
    activation_checkpointing: bool = True
    geometry_anchors: str = "teacher_only"  # Legacy files retain their original protocol.
    metric: str = "local"
    local_metric_weight: float = 0.5
    independent_model: str = ""
    independent_revision: str = ""

    @classmethod
    def load(cls, path):
        cfg = cls(**json.loads(Path(path).read_text()))
        for key in ("teacher_steps", "student_steps", "teacher_samples", "anchors_per_source",
                    "rank", "student_batch", "teacher_batch", "updates", "accumulation_steps",
                    "lora_rank", "checkpoint_every"):
            if getattr(cfg, key) < 1:
                raise ValueError(f"{key} must be positive")
        if not 1 <= cfg.gradient_steps <= cfg.student_steps:
            raise ValueError("gradient_steps must be between 1 and student_steps")
        if cfg.teacher_samples < max(cfg.anchors_per_source, cfg.teacher_batch):
            raise ValueError("teacher_samples must cover anchors_per_source and teacher_batch")
        if cfg.student_anchors_per_prompt is not None:
            if type(cfg.student_anchors_per_prompt) is not int or cfg.student_anchors_per_prompt < 1:
                raise ValueError("student_anchors_per_prompt must be a positive integer")
            if cfg.teacher_source != "cached_comparisons" or cfg.geometry_anchors != "balanced":
                raise ValueError("Separate student anchor counts require balanced cached comparisons")
        if cfg.student_batch < 2 or cfg.teacher_batch < 2:
            raise ValueError("Use at least two images per prompt for distribution matching")
        if cfg.precision not in {"fp16", "bf16", "fp32"}:
            raise ValueError("precision must be fp16, bf16, or fp32")
        if cfg.teacher_source not in {"generated", "cached_comparisons"}:
            raise ValueError("Unknown teacher_source")
        if cfg.geometry_anchors not in {"teacher_only", "balanced"}:
            raise ValueError("Unknown geometry anchor population")
        if cfg.metric not in {"local", "global", "mixture", "euclidean"}:
            raise ValueError("Unknown transport metric")
        if not 0 <= cfg.local_metric_weight <= 1:
            raise ValueError("local_metric_weight must lie in [0,1]")
        if cfg.comparison_gradient != "scalar_score":
            raise ValueError("This pipeline uses scalar-score gradients at both comparison images")
        if any(r < 64 or r % 8 for r in (cfg.teacher_resolution, cfg.student_resolution)):
            raise ValueError("Resolutions must be multiples of 8 and at least 64")
        if min(cfg.teacher_guidance, cfg.student_guidance) <= 1:
            raise ValueError("This sampler expects classifier-free guidance > 1")
        if min(cfg.epsilon, cfg.learning_rate, cfg.max_grad_norm) <= 0 or cfg.preservation_weight < 0:
            raise ValueError("Invalid loss/optimizer settings")
        return cfg

    def to_dict(self):
        return asdict(self)


def read_prompts(path):
    path = Path(path)
    lines = [s.strip() for s in path.read_text().splitlines() if s.strip()]
    prompts = [json.loads(s)["prompt"] for s in lines] if path.suffix == ".jsonl" else lines
    if not prompts or any(not isinstance(p, str) or not p.strip() for p in prompts):
        raise ValueError("Expected nonempty prompts, one per line or JSONL {prompt: ...}")
    if len(set(prompts)) != len(prompts):
        raise ValueError("Remove duplicate prompts so prompts are uniformly weighted")
    return prompts


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def protocol(cfg, prompts):
    # Training hyperparameters may change without invalidating fixed geometry.
    keys = ("teacher_model", "student_model", "pickscore_model", "pickscore_processor",
            "teacher_revision", "student_revision", "pickscore_revision", "processor_revision",
            "precision", "seed", "teacher_resolution", "student_resolution", "teacher_steps",
            "student_steps", "teacher_guidance", "student_guidance", "teacher_samples",
            "anchors_per_source", "rank")
    keys += ("teacher_variant", "student_variant")
    keys += ("teacher_source", "comparison_manifest_sha256", "comparison_gradient")
    extra = {"geometry_anchors": cfg.geometry_anchors} if cfg.geometry_anchors != "teacher_only" else {}
    if cfg.student_anchors_per_prompt is not None:
        extra.update(student_anchors_per_prompt=cfg.student_anchors_per_prompt,
                     anchor_source_weights=[0.5, 0.5])
    return {**extra, "version": 1, "features": "pickscore-pooled-before-projection",
            "preprocess": "torch-bicubic-antialias-center-crop-float32-v1",
            "teacher_sampling_settings_applicable": cfg.teacher_source == "generated",
            "sampler": "DDIM-eta0", "prompts": prompts,
            **{k: getattr(cfg, k) for k in keys}}


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2) + "\n")
