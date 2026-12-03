"""Read-only, standard-library extraction of allowlisted experiment telemetry.

``collect_payload(root)`` returns ``config``, ``history``, ``summary`` and
``warnings``. History is a sorted list of ``{step: int, metrics: dict}``;
metric/summary values are finite numbers or booleans. Config additionally permits
only enumerated categorical strings and enumerated public model identifiers.
Warnings are local diagnostics and MUST NOT be sent to an external service.

No raw rows, prompts, prompt IDs, paths, image/checkpoint contents, hashes, source
code, arbitrary strings, or environment metadata are part of the payload. This
module neither imports an SDK nor changes any scientific artifact. Train rows
are successful-update records; their ``grad_norm`` is the repository's total
pre-clipping norm after AMP unscaling, never the scaled retry-event norm.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from statistics import fmean


NUMERIC_CONFIG = frozenset("seed teacher_resolution student_resolution teacher_steps student_steps gradient_steps teacher_guidance student_guidance teacher_samples anchors_per_source rank min_teacher_samples geometry_anchor_total student_batch teacher_batch epsilon preservation_weight learning_rate updates accumulation_steps lora_rank max_grad_norm checkpoint_every beta tie_tolerance".split())
BOOLEAN_CONFIG = frozenset("strict_numerics variable_teacher_samples activation_checkpointing".split())
CATEGORICAL_CONFIG = {
    "precision": {"fp16", "bf16", "fp32"},
    "teacher_variant": {"fp16", "bf16", "fp32"},
    "student_variant": {"fp16", "bf16", "fp32"},
    "teacher_source": {"generated", "cached_comparisons"},
    "teacher_image_policy": {"native", "student_resolution"},
    "comparison_gradient": {"scalar_score"},
    "geometry_anchors": {"teacher_only", "balanced", "balanced_fill"},
    "ot_sample_policy": {"fixed", "match_teacher"},
    "prompt_sampling": {"with_replacement", "shuffled_epochs"},
    "preference_source": {"pickscore", "human"},
    "pairing_policy": {"original_pairs", "bank_cover"},
    "teacher_model": {"stabilityai/stable-diffusion-xl-base-1.0", "cached SDXL-family image pairs"},
    "student_model": {"stable-diffusion-v1-5/stable-diffusion-v1-5", "runwayml/stable-diffusion-v1-5"},
    "pickscore_model": {"yuvalkirstain/PickScore_v1"},
    "pickscore_processor": {"laion/CLIP-ViT-H-14-laion2B-s32B-b79K"},
}
COMMON_TRAIN = frozenset("learning_rate step_seconds grad_norm peak_cuda_gib parameter_delta_l2".split())
OT_TRAIN = frozenset("loss transport preservation student_pickscore original_pickscore teacher_pickscore pickscore_gain projected_drift_squared negative_reward student_diversity_squared original_diversity_squared teacher_diversity_squared".split())
DPO_TRAIN = frozenset("loss logit winner_mse loser_mse reference_winner_mse reference_loser_mse implicit_accuracy beta pairs_processed unique_image_visits image_appearances".split())
EVALUATION = frozenset("original_pickscore adapted_pickscore teacher_pickscore pickscore_gain pickscore_win_fraction original_transport adapted_transport transport_improvement preservation_squared projected_drift_squared adapted_diversity_squared original_diversity_squared teacher_diversity_squared adapted_pixel_diversity original_pixel_diversity".split())
GEOMETRY = frozenset("rank feature_dimension train_comparisons heldout_comparisons train_prompts heldout_prompts train_gradients numerical_rank trace_H retained_energy heldout_retained_energy train_labeled_comparisons heldout_labeled_comparisons train_pickscore_preference_accuracy heldout_pickscore_preference_accuracy".split())
PROBE_GRADIENTS = frozenset("transport_norm raw_preservation_norm weighted_preservation_norm weighted_preservation_to_transport_ratio transport_preservation_cosine combined_norm_from_component_sum".split())


def _finite(value):
    if type(value) not in (int, float):
        return False
    try:
        return math.isfinite(value)
    except OverflowError:
        return False


def _mapping(value):
    return value if isinstance(value, dict) else {}


def _number_fields(source, keys, prefix, output):
    for name in sorted(keys):
        value = source.get(name)
        if _finite(value):
            output[prefix + name] = value


def _safe_path(root, relative, warnings):
    path = root / relative
    try:
        if not path.resolve().is_relative_to(root):
            warnings.append("Skipped an input resolving outside the selected run directory.")
            return None
        if not path.is_file():
            return None
        return path
    except (OSError, RuntimeError):
        warnings.append("An input could not be accessed.")
        return None


def _json(root, relative, warnings):
    path = _safe_path(root, relative, warnings)
    if path is None:
        return {}
    try:
        if path.stat().st_size > 16 * 1024 * 1024:
            warnings.append("Skipped an oversized JSON report.")
            return {}
        return _mapping(json.loads(path.read_text(encoding="utf-8")))
    except (OSError, UnicodeError, ValueError):
        warnings.append("Skipped an unreadable or incomplete JSON report.")
        return {}


def _config(raw, method):
    clean = {"method": method}
    for key in sorted(NUMERIC_CONFIG):
        if _finite(raw.get(key)):
            clean[key] = raw[key]
    for key in sorted(BOOLEAN_CONFIG):
        if type(raw.get(key)) is bool:
            clean[key] = raw[key]
    for key, choices in CATEGORICAL_CONFIG.items():
        value = raw.get(key)
        if isinstance(value, str) and value in choices:
            clean[key] = value
    return clean


def _history(root, config, warnings):
    path = _safe_path(root, "train.jsonl", warnings)
    if path is None:
        return []
    is_dpo = config["method"] == "diffusion_dpo"
    fields = DPO_TRAIN if is_dpo else OT_TRAIN
    by_step, rejected = {}, 0
    try:
        with path.open(encoding="utf-8") as stream:
            for line in stream:
                # Writers append newline-terminated rows. Do not race their last write.
                if not line.endswith("\n"):
                    rejected += 1
                    continue
                try:
                    row = _mapping(json.loads(line))
                except ValueError:
                    rejected += 1
                    continue
                step = row.get("step")
                if type(step) is not int or step < 1 or not _finite(row.get("loss")):
                    rejected += 1
                    continue
                if any(key in row and not _finite(row[key]) for key in fields | COMMON_TRAIN):
                    rejected += 1
                    continue
                metrics = {}
                _number_fields(row, COMMON_TRAIN, "train/", metrics)
                _number_fields(row, fields, "train/dpo/" if is_dpo else "train/", metrics)
                if not is_dpo and _finite(row.get("preservation")) and _finite(config.get("preservation_weight")):
                    weighted = row["preservation"] * config["preservation_weight"]
                    if _finite(weighted):
                        metrics["train/weighted_preservation"] = weighted
                threshold, norm = config.get("max_grad_norm"), row.get("grad_norm")
                if _finite(threshold) and threshold > 0 and _finite(norm) and norm >= 0:
                    metrics["train/clip_threshold"] = threshold
                    metrics["train/clipped"] = norm > threshold
                by_step[step] = {"step": step, "metrics": metrics}
    except (OSError, UnicodeError):
        warnings.append("Training history could not be read completely.")
    if rejected:
        warnings.append(f"Skipped {rejected} incomplete or invalid training rows.")
    return [by_step[step] for step in sorted(by_step)]


def _mean_ci(value, prefix, summary):
    record = _mapping(value)
    if _finite(record.get("mean")):
        summary[prefix + "/mean"] = record["mean"]
    ci = record.get("ci95")
    if isinstance(ci, list) and len(ci) == 2 and all(_finite(v) for v in ci) and ci[0] <= ci[1]:
        summary[prefix + "/ci95_low"], summary[prefix + "/ci95_high"] = ci


def _evaluation(root, method, warnings, summary):
    base = "matched-evaluation/" if method == "diffusion_dpo" else ""
    report = _json(root, base + "evaluation-report.json", warnings)
    if not report and base:
        base = ""
        report = _json(root, "evaluation-report.json", warnings)
    _number_fields(report, ("heldout_prompts", "samples_per_prompt"), "eval/", summary)
    metrics = _mapping(report.get("metrics"))
    for name in sorted(EVALUATION):
        _mean_ci(metrics.get(name), "eval/" + name, summary)
    comparison = _json(root, base + "matched-comparison.json", warnings)
    _number_fields(comparison, ("prompts", "original_score_max_abs_difference", "original_score_tolerance"), "eval/paired/", summary)
    for name in ("identical_prompt_ids_and_sample_seeds", "original_scores_within_tolerance"):
        if type(comparison.get(name)) is bool:
            summary["eval/paired/" + name] = comparison[name]
    _mean_ci(comparison.get("adapted_pickscore_difference_current_minus_source"),
             "eval/paired/adapted_pickscore_difference_current_minus_source", summary)


def _diagnostics(root, warnings, summary):
    report = _json(root, "diagnostics/training-diagnostics.json", warnings)
    if report.get("schema_version") == 1:
        sections = {
            "prompt_sampling": "population actual_draws actual_unique actual_coverage_fraction expected_unique_under_uniform_sampling",
            "scalar_loss_scales": "preservation_weight mean_transport mean_raw_preservation mean_weighted_preservation weighted_preservation_to_transport_ratio",
            "amp_retries": "events events_without_step",
        }
        for section, keys in sections.items():
            _number_fields(_mapping(report.get(section)), keys.split(), "diagnostics/" + section + "/", summary)
    # Paths and prompt IDs identify input records locally but never become metric keys.
    for path in sorted((root / "diagnostics").glob("probe-*/report.json")):
        probe = _json(root, path.relative_to(root), warnings)
        if probe.get("schema_version") not in (None, 1, 2):
            continue
        step = probe.get("checkpoint_step")
        if type(step) is not int or step < 0:
            continue
        cfg = _config(_mapping(probe.get("configuration")), "unknown")
        precision = cfg.get("precision", "unspecified")
        checkpointing = cfg.get("activation_checkpointing")
        suffix = "checkpointing_on" if checkpointing is True else "checkpointing_off" if checkpointing is False else "checkpointing_unspecified"
        prefix = f"probe/checkpoint_{step}/{precision}/{suffix}/"
        records = probe.get("records")
        if not isinstance(records, list):
            continue
        for phase in ("zero_lora", "checkpoint"):
            selected = [r for r in records if isinstance(r, dict) and r.get("phase") == phase]
            for name in sorted(PROBE_GRADIENTS):
                values = [_mapping(r.get("parameter_gradients")).get(name) for r in selected]
                values = [v for v in values if _finite(v)]
                if values:
                    try:
                        mean = fmean(values)
                    except OverflowError:
                        continue
                    if _finite(mean):
                        summary[prefix + phase + "/" + name + "/mean"] = mean
                        summary[prefix + phase + "/" + name + "/observations"] = len(values)


def collect_payload(root):
    """Return sanitized scalar telemetry; ``warnings`` are local-only information.

    Config priority is training config, diagnostic config, resolved config, then
    the DPO wrapper's nested config. DPO beta and explicit label/pairing choices
    are read from its wrapper. Numeric history is deduplicated by successful step
    (last complete valid row wins). Evaluation confidence intervals are summary
    values, not training observations. Missing reports are normal during a run.
    """
    root, warnings = Path(root).resolve(), []
    if not root.is_dir():
        return {"config": {"method": "unknown"}, "history": [], "summary": {},
                "warnings": ["Run directory is not available yet."]}
    dpo = _json(root, "dpo-config.json", warnings)
    diagnostic = _json(root, "diagnostic-config.json", warnings)
    raw = (_json(root, "train-config.json", warnings) or diagnostic
           or _json(root, "resolved-config.json", warnings) or _mapping(dpo.get("config")))
    method = "diffusion_dpo" if dpo else "controlled_diagnostic" if diagnostic else "ot" if raw else "unknown"
    raw = dict(raw)
    if dpo:
        for key in ("beta", "tie_tolerance", "preference_source", "pairing_policy"):
            if key in dpo:
                raw[key] = dpo[key]
    config = _config(raw, method)
    history = _history(root, config, warnings)
    summary = {"train/recorded_updates": len(history)} if history else {}
    if history:
        summary["train/last_step"] = history[-1]["step"]
        flags = [row["metrics"]["train/clipped"] for row in history if "train/clipped" in row["metrics"]]
        if flags:
            summary.update({"train/clipping_observations": len(flags), "train/clipped_updates": sum(flags),
                            "train/clipped_fraction": sum(flags) / len(flags)})
    geometry = _json(root, "geometry-report.json", warnings)
    _number_fields(geometry, GEOMETRY, "geometry/", summary)
    _evaluation(root, method, warnings, summary)
    _diagnostics(root, warnings, summary)
    return {"config": config, "history": history, "summary": summary, "warnings": warnings}
