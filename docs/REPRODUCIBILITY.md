# Model fitting and evidence map

The [submission README](../README.md) maps the December 6 figures and tables to outputs. The methods below also cover the team’s earlier diagnostics.

| Included result | Code | Evidence |
| --- | --- | --- |
| SigLIP judges and data/capacity comparisons | `preference/attention_large.py`, `train_large_frozen.py`, `train_large_lora.py`, `train_frozen_sweep.py`, `regularization_phase.py` | `paper/evidence/reward_models/` |
| Synthetic frontier and style/corruption controls | `synthetic/overnight.py`, `style_reward_rank.py`, `refined_euclidean.py` | `configs/`, `paper/evidence/synthetic_plot_means.json`, `synthetic_seed_analysis.json` |
| DPO style ablations | `synthetic/dpo_style_ablation.py`, `scripts/analyze_dpo_style_ablation.py` | `paper/evidence/dpo_ablation/` (608 endpoints) |
| Gradient coverage, stability, dataset transfer | `preference/analyze_pickscore_subspace.py`, `analyze_revision_controls.py`, `clean_subspace_coverage.py`, `run_hpdv3_geometry.py` | `paper/evidence/coverage_prompt_clean.json`, `revision_controls.json` |
| Repeated nested preference-head CV | `preference/repeat_subspace_linear_heads.py`, `train_subspace_linear_heads.py` | `paper/evidence/repeated_folds/`, prompt metrics and summaries |
| Concepts, wording, margin regressions | `preference/semantic_geometry.py`, `analyze_subspace_interpretability.py`, `semantic_paraphrase_check.py`, `bootstrap_concept_alignment.py` | `paper/evidence/interpretability_analysis.json`, concept inputs and alignment draws |
| Orthogonal concept span | `paper/analyze_concept_basis.py` | `paper/evidence/concept_basis_inputs.npz` |
| Nonlinear feature responses | `preference/compute_concept_responses.py` (VM), `paper/python/verify_semantic_statistics.py` | `paper/evidence/nonlinear/` |
| Training failures and derivatives | [diagnostic guide](DIFFUSION_TRAINING.md) | `paper/evidence/diagnostics/` |

The three-figure command in [paper/README.md](../paper/README.md) is CPU-only
saved-data processing. It does not train or call encoders. Model fitting and GPU
diagnostics require the original dataset revisions, cached features, bank and
geometry files, pretrained models, and recorded seeds/settings. These external
inputs are not reconstructed from plotted points. Check each script's `--help`;
historical data-layout defaults must be supplied on a new machine.

The original frozen CLIP judges, six checkpoints, preprocessing and head-training recipes are in [reward_model](../reward_model/README.md). The [512px GPU workflow](IMAGE_REPRODUCTION.md) covers all SPOT variants and both DPO evaluation schedules. The [teacher-image SFT baseline](../experiments/diffusion_training/baselines/teacher_image_sft/README.md) contains data generation, training and evaluation. The [PickScore geometry study](../analysis/pickscore_geometry/README.md) includes its two cached embedding matrices.
