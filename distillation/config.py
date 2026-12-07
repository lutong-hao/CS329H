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
    strict_numerics: bool = False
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
    rank: int = 64
    teacher_source: str = "generated"
    teacher_image_policy: str = "native"
    comparison_manifest_sha256: str = ""
    comparison_gradient: str = "scalar_score"
    geometry_anchors: str = "teacher_only"
    variable_teacher_samples: bool = False
    min_teacher_samples: int = 2
    geometry_anchor_total: int = 64
    ot_sample_policy: str = "fixed"
    student_batch: int = 4
    teacher_batch: int = 8
    epsilon: float = 0.05
    preservation_weight: float = 1.0
    learning_rate: float = 1e-4
    updates: int = 1000
    accumulation_steps: int = 1
    prompt_sampling: str = "with_replacement"
    lora_rank: int = 8
    max_grad_norm: float = 1.0
    checkpoint_every: int = 100
    activation_checkpointing: bool = True
    # None keeps historical adapters enabled throughout denoising.
    lora_active_steps: int | None = None
    save_original_anchor_pngs: bool = False

    def __post_init__(self):
        if type(self.save_original_anchor_pngs) is not bool or (
                self.save_original_anchor_pngs and self.geometry_anchors != "balanced_fill"):
            raise ValueError("Saving original anchor PNGs requires balanced_fill geometry")
        if self.lora_active_steps is not None and (
                type(self.lora_active_steps) is not int or
                not 1 <= self.lora_active_steps <= self.student_steps or
                self.gradient_steps != self.lora_active_steps):
            raise ValueError("Gated LoRA requires gradient_steps == lora_active_steps within the denoising schedule")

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
        if cfg.student_batch < 2 or cfg.teacher_batch < 2:
            raise ValueError("Use at least two images per prompt for distribution matching")
        if cfg.precision not in {"fp16", "bf16", "fp32"}:
            raise ValueError("precision must be fp16, bf16, or fp32")
        if type(cfg.strict_numerics) is not bool:
            raise ValueError("strict_numerics must be a Boolean")
        if cfg.prompt_sampling not in {"with_replacement", "shuffled_epochs"}:
            raise ValueError("prompt_sampling must be with_replacement or shuffled_epochs")
        if cfg.teacher_source not in {"generated", "cached_comparisons"}:
            raise ValueError("Unknown teacher_source")
        if cfg.teacher_image_policy not in {"native", "student_resolution"}:
            raise ValueError("teacher_image_policy must be native or student_resolution")
        if cfg.teacher_image_policy != "native" and cfg.teacher_source != "cached_comparisons":
            raise ValueError("student_resolution teacher preprocessing requires cached_comparisons")
        if cfg.comparison_gradient != "scalar_score":
            raise ValueError("This pipeline uses scalar-score gradients at both comparison images")
        if cfg.geometry_anchors not in {"teacher_only", "balanced", "balanced_fill"}:
            raise ValueError("geometry_anchors must be teacher_only, balanced or balanced_fill")
        if type(cfg.variable_teacher_samples) is not bool:
            raise ValueError("variable_teacher_samples must be a Boolean")
        if (type(cfg.min_teacher_samples) is not int or cfg.min_teacher_samples < 2
                or cfg.variable_teacher_samples and cfg.min_teacher_samples > cfg.teacher_samples):
            raise ValueError("min_teacher_samples must be >=2 and fit the variable teacher bank")
        if type(cfg.geometry_anchor_total) is not int or cfg.geometry_anchor_total < 4:
            raise ValueError("geometry_anchor_total must be an integer >=4")
        if cfg.variable_teacher_samples and cfg.teacher_source != "cached_comparisons":
            raise ValueError("Variable teacher banks require cached_comparisons")
        if cfg.variable_teacher_samples and cfg.geometry_anchors != "balanced_fill":
            raise ValueError("Variable teacher banks require balanced_fill geometry")
        if cfg.geometry_anchors == "balanced_fill" and (
                not cfg.variable_teacher_samples or cfg.geometry_anchor_total <= cfg.teacher_samples):
            raise ValueError("balanced_fill requires variable teachers and room for original anchors")
        if cfg.ot_sample_policy not in {"fixed", "match_teacher"}:
            raise ValueError("ot_sample_policy must be fixed or match_teacher")
        if cfg.ot_sample_policy == "match_teacher" and not cfg.variable_teacher_samples:
            raise ValueError("match_teacher requires a variable teacher bank")
        if any(r < 64 or r % 8 for r in (cfg.teacher_resolution, cfg.student_resolution)):
            raise ValueError("Resolutions must be multiples of 8 and at least 64")
        if min(cfg.teacher_guidance, cfg.student_guidance) <= 1:
            raise ValueError("This sampler expects classifier-free guidance > 1")
        if min(cfg.epsilon, cfg.learning_rate, cfg.max_grad_norm) <= 0 or cfg.preservation_weight < 0:
            raise ValueError("Invalid loss/optimizer settings")
        return cfg

    def to_dict(self):
        values = asdict(self)
        if self.lora_active_steps is None:
            # Existing run requests and checkpoint fingerprints use this layout.
            del values["lora_active_steps"]
        if not self.save_original_anchor_pngs:
            del values["save_original_anchor_pngs"]
        return values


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
    result = {"version": 1, "features": "pickscore-pooled-before-projection",
            "preprocess": "torch-bicubic-antialias-center-crop-float32-v1",
            "teacher_sampling_settings_applicable": cfg.teacher_source == "generated",
            "sampler": "DDIM-eta0", "prompts": prompts,
            **{k: getattr(cfg, k) for k in keys}}
    # Keep legacy geometry/checkpoints readable; balanced cached anchors require
    # a new protocol and must never be silently mixed with teacher-only banks.
    if cfg.teacher_source == "cached_comparisons" and cfg.geometry_anchors != "teacher_only":
        result.update(version=2, geometry_anchors=cfg.geometry_anchors,
                      geometry_anchor_seed_scheme='sha256-base-comparison-original-anchor-row-sample-v1')
    # Omit the new default entirely from historical protocols. A strict run
    # gets a distinct identity because GPU kernel policy can change its images,
    # anchor gradients and geometry even with identical random seeds.
    if cfg.strict_numerics:
        result.update(version=3, strict_numerics=True, numerical_policy_version=1)
    if cfg.variable_teacher_samples or cfg.geometry_anchors == "balanced_fill":
        result.update(version=4, variable_teacher_samples=cfg.variable_teacher_samples,
                      min_teacher_samples=cfg.min_teacher_samples,
                      geometry_anchor_total=cfg.geometry_anchor_total,
                      geometry_source_weighting="equal-source-means-equal-prompts-v1",
                      original_anchor_cache="features-scores-gradients-seeds-tensor-hashes-v1")
    # Preserve every historical native-image protocol identity. Applying an
    # additional pixel-space crop changes cached teacher scores/gradients and
    # requires a fresh geometry, including when the source JPEGs are unchanged.
    if cfg.teacher_image_policy != "native":
        from .image_preprocessing import RESIZE_PREPROCESSING
        result.update(version=5, teacher_image_policy=cfg.teacher_image_policy,
                      teacher_image_preprocessing=RESIZE_PREPROCESSING,
                      teacher_input_resolution=cfg.student_resolution)
    return result


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2) + "\n")
