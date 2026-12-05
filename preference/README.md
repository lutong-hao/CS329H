# Preference models and reward geometry

This directory contains the reward-model training, cached-feature evaluation,
subspace analysis, and natural-language concept experiments used by the project.
Run scripts from the repository root; use each script's `--help` where provided.

## Code map

| Task | Main files |
| --- | --- |
| Prepare comparisons and data splits | `prepare.py`, `prepare_benchmarks.py`, `plan_random_expansion.py`, `materialize_random_expansion.py` |
| Extract frozen image/text features | `large_attention_cache.py`, `extract_random_expansion.py`, `frozen_sweep_common.py` |
| Train reward heads and LoRA variants | `siglip.py`, `siglip_lora.py`, `attention.py`, `attention_large.py`, `train_large_frozen.py`, `train_large_lora.py` |
| Train the frozen-feature sweep | `prepare_expanded_training.py`, `run_frozen_sweep.py`, `train_frozen_sweep.py`, `regularization_phase.py` |
| Evaluate the selected checkpoint | `test_frozen_sweep_winner.py`, `evaluate_frozen_snapshots.py`, `run_checkpoint_benchmarks.py` |
| Measure reward-gradient geometry | `pretrained_geometry.py`, `attention_geometry.py`, `run_hpdv3_geometry.py`, `analyze_pickscore_subspace.py` |
| Fit subspace heads and repeated prompt CV | `train_subspace_linear_heads.py`, `repeat_subspace_linear_heads.py`, `clean_subspace_coverage.py` |
| Interpret directions | `semantic_geometry.py`, `semantic_trained.py`, `analyze_subspace_interpretability.py`, `bootstrap_concept_alignment.py` |
| Check data and analysis integrity | `audit_*`, `check_*`, `semantic_statistics.py`, `semantic_uncertainty.py` |

The `cpu_*` modules retain the earlier linear/MLP reward baselines; `qwen.py`
retains the separate model comparison implementation. Their presence does not
imply a completed result beyond the evidence reported in the paper.

## Paper analyses

The [expanded semantic protocol](SEMANTIC_EXPANDED.md) documents the 40-concept
study and its controls. [SEMANTIC_GEOMETRY.md](SEMANTIC_GEOMETRY.md) explains the
earlier prompt-only control and the distinction between pooled image features
and shared text/image coordinates.

The current compression analysis uses repeated prompt-group cross-validation,
with gradient, PCA, prompt-derived, random, and uncompressed references.
[The reproduction map](../docs/REPRODUCIBILITY.md) links each analysis to its
implementation. [The paper folder](../paper/README.md) contains saved fold
predictions, compact numerical inputs, current figures, and interpretation limits.

## Environments and data

`requirements.txt` records the reward-training environment. Original image
banks, feature caches, comparison manifests, and checkpoints are external data.
The scripts verify recorded manifests and model revisions; arbitrary replacement
files are not equivalent experiment inputs. Many training commands accept
`--root`, `--sweep`, or `--data`; historical defaults refer to the original data
layout. Supply the corresponding paths for your machine.

`smoke_frozen_sweep.py`, `smoke_expanded_training.py`, and
`smoke_regularization_phase.py` are data-dependent integration checks for actual
updates and exact resume. They are retained deliberately. Similarly,
`test_frozen_sweep_winner.py` is the held-out evaluator called by the supervisor,
not a disposable unit-test file. Lightweight numerical tests live in `../tests/`.

Old VM startup scripts, queue wrappers, fixed systemd services, and session-status
notes are preserved in Git history. They are not required to run the Python
implementations. See [the source inventory](../reproducibility/README.md) for
restoring original run sources.
